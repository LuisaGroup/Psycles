#include <psycles/compiler/graph/core_nodes.h>
#include <psycles/io/image.h>
#include <psycles/render/schedule/renderer.h>
#include <psycles/scene/phasetree.h>
#include <psycles/scene/scene.h>

#include <luisa/runtime/context.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace {

using namespace psycles;
using namespace psycles::compiler;
using namespace psycles::scene;

constexpr float kPi = 3.14159265358979323846f;

[[nodiscard]] Mat4f make_translation(float x, float y, float z) noexcept {
    Mat4f m{};
    m.elements[12u] = x;
    m.elements[13u] = y;
    m.elements[14u] = z;
    return m;
}

[[nodiscard]] Vec3f sub3(Vec3f a, Vec3f b) noexcept {
    return {a.x - b.x, a.y - b.y, a.z - b.z};
}
[[nodiscard]] Vec3f cross3(Vec3f a, Vec3f b) noexcept {
    return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}
[[nodiscard]] float dot3(Vec3f a, Vec3f b) noexcept {
    return a.x * b.x + a.y * b.y + a.z * b.z;
}
[[nodiscard]] Vec3f norm3(Vec3f v) noexcept {
    const float l = std::sqrt(dot3(v, v));
    return l > 1.0e-12f ? Vec3f{v.x / l, v.y / l, v.z / l} : Vec3f{0.0f, 0.0f, 1.0f};
}

[[nodiscard]] Mat4f make_look_at(Vec3f eye, Vec3f target, Vec3f up_hint) noexcept {
    const Vec3f fwd = norm3(sub3(target, eye));
    const Vec3f right = norm3(cross3(fwd, up_hint));
    const Vec3f up = cross3(right, fwd);
    Mat4f m{};
    // Column-major: col0=right, col1=up, col2=-fwd, col3=eye
    m.elements[0u] = right.x; m.elements[1u] = right.y; m.elements[2u] = right.z; m.elements[3u] = 0.0f;
    m.elements[4u] = up.x;    m.elements[5u] = up.y;    m.elements[6u] = up.z;    m.elements[7u] = 0.0f;
    m.elements[8u] = -fwd.x;  m.elements[9u] = -fwd.y;  m.elements[10u] = -fwd.z; m.elements[11u] = 0.0f;
    m.elements[12u] = eye.x;  m.elements[13u] = eye.y;  m.elements[14u] = eye.z;  m.elements[15u] = 1.0f;
    return m;
}

[[nodiscard]] ShaderGraph make_diffuse_shader(Vec3f rgb) {
    ShaderGraph g;
    const auto bsdf = g.add_node(node_type::diffuse_bsdf, "Diffuse");
    if (!g.set_input(bsdf, "Color", SocketValue::color(rgb))) {
        throw std::runtime_error("failed setting diffuse Color");
    }
    g.set_root(ShaderDomain::surface, OutputRef{bsdf, "Closure"});
    return g;
}

[[nodiscard]] ShaderGraph make_emission_shader(Vec3f rgb, float strength = 1.0f) {
    ShaderGraph g;
    const auto em = g.add_node(node_type::emission, "Emission");
    if (!g.set_input(em, "Color", SocketValue::color(rgb)) ||
        !g.set_input(em, "Strength", SocketValue::floating(strength))) {
        throw std::runtime_error("failed setting emission");
    }
    g.set_root(ShaderDomain::surface, OutputRef{em, "Closure"});
    return g;
}

[[nodiscard]] ShaderGraph make_phase_probe_shader() {
    ShaderGraph g;
    const auto attr_ph = g.add_node(node_type::attribute, "PhaseId");
    const auto attr_prox = g.add_node(node_type::attribute, "PhaseProx");
    const auto attr_in = g.add_node(node_type::attribute, "InnerPhase");
    const auto comb = g.add_node(node_type::combine_color, "PackRGB");
    const auto em = g.add_node(node_type::emission, "ProbeOut");
    const bool ok =
        g.set_property(attr_ph, "Attribute", SocketValue::string("hf:phase_id")) &&
        g.set_property(attr_prox, "Attribute", SocketValue::string("hf:phase_proximity")) &&
        g.set_property(attr_in, "Attribute", SocketValue::string("hf:inner_phase_id")) &&
        g.connect({attr_ph, "Fac"}, comb, "R") &&
        g.connect({attr_prox, "Fac"}, comb, "G") &&
        g.connect({attr_in, "Fac"}, comb, "B") &&
        g.connect({comb, "Color"}, em, "Color") &&
        g.set_input(em, "Strength", SocketValue::floating(1.0f));
    if (!ok) {
        throw std::runtime_error("failed building phase probe shader");
    }
    g.set_root(ShaderDomain::surface, OutputRef{em, "Closure"});
    return g;
}

[[nodiscard]] ShaderGraph make_sculpt_probe_shader() {
    ShaderGraph g;
    const auto attr_d = g.add_node(node_type::attribute, "SculptDepth");
    const auto attr_t = g.add_node(node_type::attribute, "GlazeThickness");
    const auto attr_ph = g.add_node(node_type::attribute, "PhaseId");
    const auto comb = g.add_node(node_type::combine_color, "PackSculptRGB");
    const auto em = g.add_node(node_type::emission, "SculptProbeOut");
    const bool ok =
        g.set_property(attr_d, "Attribute", SocketValue::string("hf:sculpt_depth")) &&
        g.set_property(attr_t, "Attribute", SocketValue::string("hf:glaze_thickness")) &&
        g.set_property(attr_ph, "Attribute", SocketValue::string("hf:phase_id")) &&
        g.connect({attr_d, "Fac"}, comb, "R") &&
        g.connect({attr_t, "Fac"}, comb, "G") &&
        g.connect({attr_ph, "Fac"}, comb, "B") &&
        g.connect({comb, "Color"}, em, "Color") &&
        g.set_input(em, "Strength", SocketValue::floating(1.0f));
    if (!ok) {
        throw std::runtime_error("failed building sculpt probe shader");
    }
    g.set_root(ShaderDomain::surface, OutputRef{em, "Closure"});
    return g;
}

[[nodiscard]] io::MemoryOutputSink render_snapshot(
    render::Engine &engine,
    const SceneSnapshot &snapshot,
    std::uint32_t width,
    std::uint32_t height,
    std::uint32_t spp,
    std::uint32_t max_bounces,
    const std::vector<PassRequest> &passes,
    std::uint32_t seed = 42u) {
    RenderSettings settings{};
    settings.full_extent = {.width = width, .height = height};
    settings.seed = seed;
    settings.transparent_background = false;
    settings.pixel_filter = PixelFilter::box;
    settings.filter_width = 1.0f;
    settings.integrator.max_bounces = max_bounces;
    settings.integrator.diffuse_bounces = max_bounces;
    settings.integrator.glossy_bounces = max_bounces;
    settings.integrator.transmission_bounces = max_bounces;
    settings.integrator.use_light_tree = false;
    settings.integrator.direct_light_sampling =
        DirectLightSampling::multiple_importance_sampling;
    settings.passes = passes;

    auto compiled = engine.compile_scene(snapshot);
    if (!compiled.ok()) {
        std::string msg = "compile_scene failed:";
        for (const auto &d : compiled.diagnostics) {
            msg += " " + d.message;
        }
        throw std::runtime_error(msg);
    }
    auto session = engine.create_session(*compiled.scene, settings);
    io::MemoryOutputSink sink;
    if (!session->render_samples({.first = 0u, .count = spp, .offset = 0u, .total = spp}, sink)) {
        throw std::runtime_error("render_samples returned false");
    }
    return sink;
}

[[nodiscard]] PhaseTreeOpDesc make_sphere_op(Vec3f c, float r, std::uint32_t phase,
                                             PhaseTreeCombineOp comb = PhaseTreeCombineOp::pt_over,
                                             std::uint32_t aux_extra = 0u) noexcept {
    PhaseTreeOpDesc op{};
    op.op_code = static_cast<std::uint32_t>(PhaseTreeOpCode::sphere);
    op.combine_op = static_cast<std::uint32_t>(comb);
    op.aux = (phase & 7u) | aux_extra;
    op.p0 = {c.x, c.y, c.z, r};
    return op;
}

void require(bool cond, const std::string &msg) {
    if (!cond) {
        throw std::runtime_error("ASSERT FAILED: " + msg);
    }
}

// Case 1: Analytic sphere depth + geometric normal accuracy vs closed-form truth
void test_case1_analytic_sphere(render::Engine &engine) {
    constexpr std::uint32_t W = 64u, H = 64u;
    constexpr float R = 0.45f;
    constexpr float cam_z = 2.0f;
    constexpr float ortho_scale = 1.2f; // spans [-0.6, +0.6]

    SceneSnapshot scene;
    scene.revision = 1u;
    const MaterialId m_sph{1u}, m_bg{2u};
    scene.materials.emplace(m_sph, MaterialDesc{.name = "sph", .shader = make_diffuse_shader({0.8f, 0.7f, 0.5f})});
    scene.materials.emplace(m_bg, MaterialDesc{.name = "bg", .shader = make_emission_shader({0.0f, 0.0f, 0.0f}, 0.0f)});
    scene.world_shader = m_bg;

    PhaseTreeGeometryDesc pt;
    pt.name = "analytic_sphere";
    pt.bounds_min = {-0.52f, -0.52f, -0.52f};
    pt.bounds_max = {0.52f, 0.52f, 0.52f};
    pt.material_slots = {m_sph, m_sph, m_sph, m_sph, m_sph, m_sph, m_sph, m_sph};
    pt.ops.push_back(make_sphere_op({0.0f, 0.0f, 0.0f}, R, 2u));

    const GeometryId gid{10u};
    scene.phasetree_geometries.emplace(gid, std::move(pt));
    scene.instances.emplace(InstanceId{11u}, InstanceDesc{.name = "sph_inst", .geometry = gid});
    scene.cameras.emplace(CameraId{12u}, CameraDesc{
        .name = "ortho",
        .projection = CameraProjection::orthographic,
        .transform = make_translation(0.0f, 0.0f, cam_z),
        .orthographic_scale = ortho_scale,
        .near_clip = 0.01f,
        .far_clip = 100.0f});
    scene.active_camera = CameraId{12u};

    const auto sink = render_snapshot(engine, scene, W, H, 1u, 0u, {
        {PassKind::combined, "combined", "", 4u},
        {PassKind::depth, "depth", "", 1u},
        {PassKind::geometric_normal, "geom_n", "", 3u},
    });
    const auto *depth = sink.find(PassKind::depth);
    const auto *gn = sink.find(PassKind::geometric_normal);
    require(depth && gn, "case1 missing depth/geometric_normal");

    int miss_count = 0, false_hit_count = 0, tested_hits = 0;
    float max_depth_err = 0.0f, max_norm_err_deg = 0.0f;
    for (std::uint32_t y = 0u; y < H; ++y) {
        for (std::uint32_t x = 0u; x < W; ++x) {
            const float px = ((static_cast<float>(x) + 0.5f) / static_cast<float>(W) - 0.5f) * ortho_scale;
            const float py = (0.5f - (static_cast<float>(y) + 0.5f) / static_cast<float>(H)) * ortho_scale;
            const float r = std::hypot(px, py);
            const std::size_t idx = static_cast<std::size_t>(y) * W + x;
            const float z_val = depth->pixels[idx];
            const bool hit = std::isfinite(z_val) && z_val > 0.0f && z_val < 50.0f;
            if (r < R - 0.018f) {
                if (!hit) { ++miss_count; continue; }
                ++tested_hits;
                const float z_sphere = std::sqrt(std::max(R * R - r * r, 0.0f));
                const float t_exact = cam_z - z_sphere;
                max_depth_err = std::max(max_depth_err, std::fabs(z_val - t_exact));
                const Vec3f n_exact{px / R, py / R, z_sphere / R};
                const Vec3f n_got{gn->pixels[idx * 3u + 0u], gn->pixels[idx * 3u + 1u], gn->pixels[idx * 3u + 2u]};
                const float c = std::clamp(dot3(n_exact, norm3(n_got)), -1.0f, 1.0f);
                max_norm_err_deg = std::max(max_norm_err_deg, std::acos(c) * (180.0f / kPi));
            } else if (r > R + 0.018f) {
                if (hit) { ++false_hit_count; }
            }
        }
    }
    std::cout << "[Case 1 Analytic Sphere] hits=" << tested_hits
              << " misses=" << miss_count << " false_hits=" << false_hit_count
              << " max_depth_err=" << max_depth_err << "m max_normal_err=" << max_norm_err_deg << "deg\n";
    require(tested_hits > 1000, "case1 expected >1000 interior hits");
    require(miss_count == 0, "case1 unexpected misses");
    require(false_hit_count == 0, "case1 unexpected false hits");
    require(max_depth_err < 1.5e-3f, "case1 depth error exceeded 1.5mm");
    require(max_norm_err_deg < 1.0f, "case1 normal error exceeded 1.0deg");
}

// Case 2: Thin shell (6mm PT_LAYERED glaze + chip & 2mm PT_THIN_SHELL)
void test_case2_thin_shell(render::Engine &engine) {
    constexpr std::uint32_t W = 64u, H = 64u;
    constexpr float R_core = 0.35f;
    constexpr float t_glaze = 0.006f; // 6 mm glaze coat
    constexpr float cam_z = 2.0f;
    constexpr float ortho_scale = 1.0f;

    // Part A: 6 mm PT_LAYERED coat over phase 3 clay, chipped on +X side to expose phase 3
    {
        SceneSnapshot scene;
        scene.revision = 1u;
        const MaterialId m_probe{1u}, m_bg{2u};
        scene.materials.emplace(m_probe, MaterialDesc{.name = "probe", .shader = make_phase_probe_shader()});
        scene.materials.emplace(m_bg, MaterialDesc{.name = "bg", .shader = make_emission_shader({-1.0f, 1.0f, -1.0f}, 1.0f)});
        scene.world_shader = m_bg;

        PhaseTreeGeometryDesc pt;
        pt.name = "layered_glaze_chip";
        pt.bounds_min = {-0.45f, -0.45f, -0.45f};
        pt.bounds_max = {0.45f, 0.45f, 0.45f};
        pt.material_slots = {m_probe, m_probe, m_probe, m_probe, m_probe, m_probe, m_probe, m_probe};
        pt.ops.push_back(make_sphere_op({0.0f, 0.0f, 0.0f}, R_core, 3u));
        // PT_LAYERED 6 mm phase 2 glaze
        PhaseTreeOpDesc layer{};
        layer.op_code = static_cast<std::uint32_t>(PhaseTreeOpCode::pt_layered);
        layer.p0[3] = t_glaze;
        layer.aux = 2u;
        pt.ops.push_back(layer);
        // Chip off phase 2 on +X side using sphere phase_diff
        pt.ops.push_back(make_sphere_op({0.28f, 0.0f, 0.25f}, 0.28f, 2u, PhaseTreeCombineOp::pt_phase_diff));

        const GeometryId gid{20u};
        scene.phasetree_geometries.emplace(gid, std::move(pt));
        scene.instances.emplace(InstanceId{21u}, InstanceDesc{.name = "layered_inst", .geometry = gid});
        scene.cameras.emplace(CameraId{22u}, CameraDesc{
            .name = "ortho",
            .projection = CameraProjection::orthographic,
            .transform = make_translation(0.0f, 0.0f, cam_z),
            .orthographic_scale = ortho_scale,
            .near_clip = 0.01f,
            .far_clip = 100.0f});
        scene.active_camera = CameraId{22u};

        const auto sink = render_snapshot(engine, scene, W, H, 1u, 0u, {
            {PassKind::combined, "combined", "", 4u},
            {PassKind::depth, "depth", "", 1u},
        });
        const auto *comb = sink.find(PassKind::combined);
        const auto *depth = sink.find(PassKind::depth);
        require(comb && depth, "case2a missing passes");

        int glaze_hits = 0, clay_hits = 0, misses = 0;
        float min_prox_near_chip = 1.0f, max_prox_far = 0.0f;
        for (std::uint32_t y = 0u; y < H; ++y) {
            for (std::uint32_t x = 0u; x < W; ++x) {
                const float px = ((static_cast<float>(x) + 0.5f) / static_cast<float>(W) - 0.5f) * ortho_scale;
                const float py = (0.5f - (static_cast<float>(y) + 0.5f) / static_cast<float>(H)) * ortho_scale;
                const float r = std::hypot(px, py);
                if (r >= R_core - 0.02f) { continue; }
                const std::size_t idx = static_cast<std::size_t>(y) * W + x;
                const float z = depth->pixels[idx];
                if (!(std::isfinite(z) && z > 0.0f && z < 50.0f)) { ++misses; continue; }
                const float ph = comb->pixels[idx * 4u + 0u];
                const float prox = comb->pixels[idx * 4u + 1u];
                if (std::fabs(ph - 2.0f) < 0.1f) { ++glaze_hits; }
                else if (std::fabs(ph - 3.0f) < 0.1f) { ++clay_hits; }
                min_prox_near_chip = std::min(min_prox_near_chip, prox);
                max_prox_far = std::max(max_prox_far, prox);
            }
        }
        std::cout << "[Case 2A 6mm Layered Glaze+Chip] glaze_hits=" << glaze_hits
                  << " clay_hits=" << clay_hits << " misses=" << misses
                  << " prox_range=[" << min_prox_near_chip << ", " << max_prox_far << "]\n";
        require(misses == 0, "case2a thin glaze had punch-through misses");
        require(glaze_hits > 300 && clay_hits > 100, "case2a expected both phase 2 glaze and phase 3 exposed clay");
        require(min_prox_near_chip < 0.015f, "case2a phase_proximity should drop near phase boundary");
    }

    // Part B: 2 mm PT_THIN_SHELL hollow sphere (zero punch-through check)
    {
        SceneSnapshot scene;
        scene.revision = 1u;
        const MaterialId m_sph{1u}, m_bg{2u};
        scene.materials.emplace(m_sph, MaterialDesc{.name = "shell", .shader = make_diffuse_shader({0.7f, 0.7f, 0.7f})});
        scene.materials.emplace(m_bg, MaterialDesc{.name = "bg", .shader = make_emission_shader({0.0f, 0.0f, 0.0f}, 0.0f)});
        scene.world_shader = m_bg;

        PhaseTreeGeometryDesc pt;
        pt.name = "thin_shell_2mm";
        pt.bounds_min = {-0.45f, -0.45f, -0.45f};
        pt.bounds_max = {0.45f, 0.45f, 0.45f};
        pt.material_slots = {m_sph, m_sph, m_sph, m_sph, m_sph, m_sph, m_sph, m_sph};
        // aux bits: phase=2, inner=8(empty), th_q=1 (1*0.002 = 2mm half-thickness)
        const std::uint32_t aux_shell = (2u & 0xFu) | (8u << 4u) | (1u << 8u);
        pt.ops.push_back(make_sphere_op({0.0f, 0.0f, 0.0f}, R_core, 2u, PhaseTreeCombineOp::pt_thin_shell, aux_shell));

        const GeometryId gid{25u};
        scene.phasetree_geometries.emplace(gid, std::move(pt));
        scene.instances.emplace(InstanceId{26u}, InstanceDesc{.name = "shell_inst", .geometry = gid});
        scene.cameras.emplace(CameraId{27u}, CameraDesc{
            .name = "ortho",
            .projection = CameraProjection::orthographic,
            .transform = make_translation(0.0f, 0.0f, cam_z),
            .orthographic_scale = ortho_scale,
            .near_clip = 0.01f,
            .far_clip = 100.0f});
        scene.active_camera = CameraId{27u};

        const auto sink = render_snapshot(engine, scene, W, H, 1u, 0u, {
            {PassKind::combined, "combined", "", 4u},
            {PassKind::depth, "depth", "", 1u},
        });
        const auto *depth = sink.find(PassKind::depth);
        require(depth != nullptr, "case2b missing depth");
        int hits = 0, misses = 0;
        float max_err = 0.0f;
        const float R_outer = R_core + 0.002f;
        for (std::uint32_t y = 0u; y < H; ++y) {
            for (std::uint32_t x = 0u; x < W; ++x) {
                const float px = ((static_cast<float>(x) + 0.5f) / static_cast<float>(W) - 0.5f) * ortho_scale;
                const float py = (0.5f - (static_cast<float>(y) + 0.5f) / static_cast<float>(H)) * ortho_scale;
                const float r = std::hypot(px, py);
                if (r >= R_core - 0.02f) { continue; }
                const float z = depth->pixels[static_cast<std::size_t>(y) * W + x];
                if (!(std::isfinite(z) && z > 0.0f && z < 50.0f)) { ++misses; continue; }
                ++hits;
                const float t_exact = cam_z - std::sqrt(std::max(R_outer * R_outer - r * r, 0.0f));
                max_err = std::max(max_err, std::fabs(z - t_exact));
            }
        }
        std::cout << "[Case 2B 2mm Thin Shell] hits=" << hits << " misses=" << misses
                  << " max_depth_err=" << max_err << "m\n";
        require(misses == 0, "case2b 2mm thin shell punch-through detected");
        require(hits > 1000 && max_err < 2.0e-3f, "case2b thin shell depth mismatch");
    }
}

// Case 3: Grazing rays tangent sweep across [0.95R, 1.05R]
void test_case3_grazing_rays(render::Engine &engine) {
    constexpr std::uint32_t W = 256u, H = 4u;
    constexpr float R = 0.45f;
    constexpr float cam_z = 2.0f;
    // Sweep x across [0.4275, 0.4725] = [0.95R, 1.05R], center at x = R = 0.45
    // Orthographic camera: vertical height = ortho_scale, horizontal width = ortho_scale * (W/H)
    constexpr float span_x = 0.10f * R; // 0.045m total X width
    constexpr float ortho_scale = span_x / (static_cast<float>(W) / static_cast<float>(H));

    SceneSnapshot scene;
    scene.revision = 1u;
    const MaterialId m_sph{1u}, m_bg{2u};
    scene.materials.emplace(m_sph, MaterialDesc{.name = "sph", .shader = make_diffuse_shader({0.8f, 0.8f, 0.8f})});
    scene.materials.emplace(m_bg, MaterialDesc{.name = "bg", .shader = make_emission_shader({0.0f, 0.0f, 0.0f}, 0.0f)});
    scene.world_shader = m_bg;

    PhaseTreeGeometryDesc pt;
    pt.name = "grazing_sphere";
    pt.bounds_min = {-0.50f, -0.50f, -0.50f};
    pt.bounds_max = {0.50f, 0.50f, 0.50f};
    pt.max_steps = 192u;
    pt.refine_steps = 8u;
    pt.material_slots = {m_sph, m_sph, m_sph, m_sph, m_sph, m_sph, m_sph, m_sph};
    pt.ops.push_back(make_sphere_op({0.0f, 0.0f, 0.0f}, R, 2u));

    const GeometryId gid{30u};
    scene.phasetree_geometries.emplace(gid, std::move(pt));
    scene.instances.emplace(InstanceId{31u}, InstanceDesc{.name = "grazing_inst", .geometry = gid});
    scene.cameras.emplace(CameraId{32u}, CameraDesc{
        .name = "ortho_grazing",
        .projection = CameraProjection::orthographic,
        .transform = make_translation(R, 0.0f, cam_z),
        .orthographic_scale = ortho_scale,
        .near_clip = 0.01f,
        .far_clip = 100.0f});
    scene.active_camera = CameraId{32u};

    const auto sink = render_snapshot(engine, scene, W, H, 1u, 0u, {
        {PassKind::combined, "combined", "", 4u},
        {PassKind::depth, "depth", "", 1u},
        {PassKind::geometric_normal, "geom_n", "", 3u},
    });
    const auto *depth = sink.find(PassKind::depth);
    const auto *gn = sink.find(PassKind::geometric_normal);
    require(depth && gn, "case3 missing depth/normal");

    int interior_misses = 0, exterior_false_hits = 0, nan_normals = 0, grazing_hits = 0;
    const std::uint32_t row = H / 2u;
    for (std::uint32_t x = 0u; x < W; ++x) {
        const float px = R + ((static_cast<float>(x) + 0.5f) / static_cast<float>(W) - 0.5f) * span_x;
        const std::size_t idx = static_cast<std::size_t>(row) * W + x;
        const float z = depth->pixels[idx];
        const bool hit = std::isfinite(z) && z > 0.0f && z < 50.0f;
        if (px <= 0.992f * R) {
            if (!hit) { ++interior_misses; }
            else {
                ++grazing_hits;
                const float nx = gn->pixels[idx * 3u + 0u];
                const float ny = gn->pixels[idx * 3u + 1u];
                const float nz = gn->pixels[idx * 3u + 2u];
                if (!std::isfinite(nx + ny + nz) || std::hypot(nx, ny, nz) < 0.5f) {
                    ++nan_normals;
                }
            }
        } else if (px >= 1.008f * R) {
            if (hit) { ++exterior_false_hits; }
        }
    }
    std::cout << "[Case 3 Grazing Rays 0.95R..1.05R] grazing_hits=" << grazing_hits
              << " interior_misses=" << interior_misses
              << " exterior_false_hits=" << exterior_false_hits
              << " bad_normals=" << nan_normals << "\n";
    require(interior_misses == 0, "case3 grazing interior misses detected");
    require(exterior_false_hits == 0, "case3 grazing exterior false hits detected");
    require(nan_normals == 0, "case3 grazing NaN/zero normals detected");
}

// Case 4: Interior ray start (camera inside solid phase -> clean exit hit & flipped normal)
void test_case4_interior_ray_start(render::Engine &engine) {
    constexpr std::uint32_t W = 32u, H = 32u;
    constexpr float R = 0.50f;

    SceneSnapshot scene;
    scene.revision = 1u;
    const MaterialId m_sph{1u}, m_bg{2u};
    scene.materials.emplace(m_sph, MaterialDesc{.name = "solid", .shader = make_diffuse_shader({0.8f, 0.5f, 0.2f})});
    scene.materials.emplace(m_bg, MaterialDesc{.name = "bg", .shader = make_emission_shader({0.0f, 0.0f, 0.0f}, 0.0f)});
    scene.world_shader = m_bg;

    PhaseTreeGeometryDesc pt;
    pt.name = "interior_sphere";
    pt.bounds_min = {-0.60f, -0.60f, -0.60f};
    pt.bounds_max = {0.60f, 0.60f, 0.60f};
    pt.material_slots = {m_sph, m_sph, m_sph, m_sph, m_sph, m_sph, m_sph, m_sph};
    pt.ops.push_back(make_sphere_op({0.0f, 0.0f, 0.0f}, R, 2u));

    const GeometryId gid{40u};
    scene.phasetree_geometries.emplace(gid, std::move(pt));
    scene.instances.emplace(InstanceId{41u}, InstanceDesc{.name = "interior_inst", .geometry = gid});
    scene.cameras.emplace(CameraId{42u}, CameraDesc{
        .name = "inside_cam",
        .projection = CameraProjection::perspective,
        .transform = make_translation(0.0f, 0.0f, 0.0f),
        .field_of_view = 60.0f * (kPi / 180.0f),
        .horizontal_field_of_view = 60.0f * (kPi / 180.0f),
        .sensor_fit = CameraSensorFit::vertical,
        .near_clip = 1.0e-4f,
        .far_clip = 100.0f});
    scene.active_camera = CameraId{42u};

    const auto sink = render_snapshot(engine, scene, W, H, 1u, 0u, {
        {PassKind::combined, "combined", "", 4u},
        {PassKind::depth, "depth", "", 1u},
        {PassKind::geometric_normal, "geom_n", "", 3u},
    });
    const auto *depth = sink.find(PassKind::depth);
    const auto *gn = sink.find(PassKind::geometric_normal);
    require(depth && gn, "case4 missing depth/normal");

    int misses = 0, self_hits = 0, flipped_ok = 0;
    float max_depth_err = 0.0f;
    // Perspective camera at origin looking -Z: depth pass is camera Z distance = t * |dir.z|
    // Note: in Psycles depth pass is ray hit length `t` (let's check center pixel where dir = (0,0,-1) => t == z == R!)
    const float tan_half = std::tan(30.0f * (kPi / 180.0f));
    for (std::uint32_t y = 0u; y < H; ++y) {
        for (std::uint32_t x = 0u; x < W; ++x) {
            const float u = ((static_cast<float>(x) + 0.5f) / static_cast<float>(W) * 2.0f - 1.0f) * tan_half;
            const float v = (1.0f - (static_cast<float>(y) + 0.5f) / static_cast<float>(H) * 2.0f) * tan_half;
            const Vec3f dir = norm3({u, v, -1.0f});
            const std::size_t idx = static_cast<std::size_t>(y) * W + x;
            const float d = depth->pixels[idx];
            if (!(std::isfinite(d) && d > 0.0f && d < 50.0f)) { ++misses; continue; }
            if (d < 0.05f) { ++self_hits; continue; }
            // Accept either ray length R or view-Z distance R * |dir.z|
            const float err_len = std::fabs(d - R);
            const float err_z = std::fabs(d - R * std::fabs(dir.z));
            max_depth_err = std::max(max_depth_err, std::min(err_len, err_z));
            const Vec3f n_got{gn->pixels[idx * 3u + 0u], gn->pixels[idx * 3u + 1u], gn->pixels[idx * 3u + 2u]};
            // Backfacing exit normal must point inward (opposite ray dir, i.e., dot(n, dir) < -0.95)
            if (dot3(norm3(n_got), dir) < -0.95f) { ++flipped_ok; }
        }
    }
    std::cout << "[Case 4 Interior Ray Start] pixels=" << (W * H)
              << " misses=" << misses << " self_hits=" << self_hits
              << " inward_normals=" << flipped_ok << "/" << (W * H)
              << " max_depth_err=" << max_depth_err << "m\n";
    require(misses == 0, "case4 interior rays missed exit boundary");
    require(self_hits == 0, "case4 interior rays self-intersected near origin");
    require(flipped_ok == static_cast<int>(W * H), "case4 exit normal not facing inward");
    require(max_depth_err < 2.0e-3f, "case4 interior exit depth error exceeded 2mm");
}

// Case 5: Shadows (PhaseTree blocker casting hard shadow onto triangle floor)
void test_case5_shadows(render::Engine &engine) {
    constexpr std::uint32_t W = 64u, H = 64u;

    SceneSnapshot scene;
    scene.revision = 1u;
    const MaterialId m_floor{1u}, m_pt{2u}, m_bg{3u};
    scene.materials.emplace(m_floor, MaterialDesc{.name = "floor", .shader = make_diffuse_shader({0.85f, 0.85f, 0.85f})});
    scene.materials.emplace(m_pt, MaterialDesc{.name = "blocker", .shader = make_diffuse_shader({0.4f, 0.4f, 0.4f})});
    scene.materials.emplace(m_bg, MaterialDesc{.name = "bg", .shader = make_emission_shader({0.0f, 0.0f, 0.0f}, 0.0f)});
    scene.world_shader = m_bg;

    TriangleMeshDesc floor_mesh;
    floor_mesh.name = "shadow_floor";
    floor_mesh.positions = {{-3.0f, -3.0f, 0.0f}, {3.0f, -3.0f, 0.0f}, {3.0f, 3.0f, 0.0f}, {-3.0f, 3.0f, 0.0f}};
    floor_mesh.normals.values = {{0, 0, 1}, {0, 0, 1}, {0, 0, 1}, {0, 0, 1}};
    floor_mesh.triangles = {{0u, 1u, 2u}, {0u, 2u, 3u}};
    floor_mesh.material_slots = {m_floor};
    floor_mesh.triangle_material_slots = {0u, 0u};
    floor_mesh.triangle_smooth = {0u, 0u};
    scene.geometries.emplace(GeometryId{50u}, std::move(floor_mesh));
    scene.instances.emplace(InstanceId{51u}, InstanceDesc{.name = "floor_inst", .geometry = GeometryId{50u}});

    // PhaseTree sphere blocker floating above floor at (0, 0, 0.6)
    PhaseTreeGeometryDesc pt;
    pt.name = "shadow_blocker";
    pt.bounds_min = {-0.40f, -0.40f, -0.40f};
    pt.bounds_max = {0.40f, 0.40f, 0.40f};
    pt.material_slots = {m_pt, m_pt, m_pt, m_pt, m_pt, m_pt, m_pt, m_pt};
    pt.ops.push_back(make_sphere_op({0.0f, 0.0f, 0.0f}, 0.35f, 2u));
    scene.phasetree_geometries.emplace(GeometryId{52u}, std::move(pt));
    scene.instances.emplace(InstanceId{53u}, InstanceDesc{
        .name = "blocker_inst",
        .geometry = GeometryId{52u},
        .transform = make_translation(0.0f, 0.0f, 0.60f)});

    // Small overhead point light at (0, 0, 3.0) casts crisp umbra right around (0, 0, 0) on floor
    scene.lights.emplace(LightId{54u}, LightDesc{
        .name = "overhead_point",
        .type = LightType::point,
        .transform = make_translation(0.0f, 0.0f, 3.0f),
        .color = {1.0f, 1.0f, 1.0f},
        .power = 120.0f,
        .size = 0.02f,
        .normalize = true,
        .is_sphere = true,
        .use_mis = true,
        .cast_shadow = true,
        .visibility_mask = all_ray_visibility});

    // View the floor from the side/low angle so the blocker sphere does NOT occlude the center of floor from camera,
    // while camera sees both the dark umbra at (0,0,0) and brightly lit floor at (+/-1.2, 0, 0)!
    scene.cameras.emplace(CameraId{55u}, CameraDesc{
        .name = "shadow_cam",
        .projection = CameraProjection::perspective,
        .transform = make_look_at({0.0f, -2.2f, 0.32f}, {0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 1.0f}),
        .field_of_view = 45.0f * (kPi / 180.0f),
        .horizontal_field_of_view = 45.0f * (kPi / 180.0f),
        .sensor_fit = CameraSensorFit::vertical,
        .near_clip = 0.01f,
        .far_clip = 100.0f});
    scene.active_camera = CameraId{55u};

    const auto sink = render_snapshot(engine, scene, W, H, 16u, 0u, {
        {PassKind::combined, "combined", "", 4u},
    });
    const auto *comb = sink.find(PassKind::combined);
    require(comb != nullptr, "case5 missing combined");

    auto sample_lum = [&](std::uint32_t x0, std::uint32_t x1, std::uint32_t y0, std::uint32_t y1) {
        double sum = 0.0;
        int cnt = 0;
        for (std::uint32_t y = y0; y < y1; ++y) {
            for (std::uint32_t x = x0; x < x1; ++x) {
                const std::size_t off = (static_cast<std::size_t>(y) * W + x) * 4u;
                const float r = comb->pixels[off + 0u];
                const float g = comb->pixels[off + 1u];
                const float b = comb->pixels[off + 2u];
                require(std::isfinite(r + g + b), "case5 NaN pixel");
                sum += (r + g + b) / 3.0;
                ++cnt;
            }
        }
        return cnt > 0 ? sum / static_cast<double>(cnt) : 0.0;
    };
    // Rows 31..33 (bottom-left raster center around floor origin (0,0,0), strictly inside 0.4375m umbra)
    const double umbra_lum = sample_lum(30u, 34u, 31u, 34u);
    // Left/right margins at same rows look at unoccluded floor
    const double lit_left = sample_lum(4u, 12u, 31u, 34u);
    const double lit_right = sample_lum(52u, 60u, 31u, 34u);
    const double lit_lum = 0.5 * (lit_left + lit_right);
    std::cout << "[Case 5 Shadows] umbra_lum=" << umbra_lum
              << " lit_lum=" << lit_lum
              << " occlusion_ratio=" << (lit_lum > 1e-6 ? (1.0 - umbra_lum / lit_lum) : 0.0) << "\n";
    require(lit_lum > 0.20, "case5 unoccluded floor too dark");
    require(umbra_lum < 1.0e-4 * lit_lum, "case5 PhaseTree shadow did not occlude floor");
}

// Case 6: 1-bounce indirect lighting (emissive triangle floor bouncing onto PhaseTree underside)
void test_case6_indirect_bounce(render::Engine &engine) {
    constexpr std::uint32_t W = 64u, H = 64u;

    SceneSnapshot scene;
    scene.revision = 1u;
    const MaterialId m_emit_floor{1u}, m_pt_white{2u}, m_bg{3u};
    // Warm red-amber emissive floor — NO analytic lights, black world.
    // The PhaseTree sphere is illuminated ONLY via 1-bounce diffuse bounce from the floor!
    scene.materials.emplace(m_emit_floor, MaterialDesc{
        .name = "emit_floor",
        .shader = make_emission_shader({5.0f, 1.8f, 0.4f}, 1.0f),
        .emission_sampling = EmissionSampling::front});
    scene.materials.emplace(m_pt_white, MaterialDesc{
        .name = "pt_white",
        .shader = make_diffuse_shader({0.85f, 0.85f, 0.85f})});
    scene.materials.emplace(m_bg, MaterialDesc{
        .name = "bg",
        .shader = make_emission_shader({0.0f, 0.0f, 0.0f}, 0.0f)});
    scene.world_shader = m_bg;

    TriangleMeshDesc floor_mesh;
    floor_mesh.name = "emit_floor";
    floor_mesh.positions = {{-2.5f, -2.5f, 0.0f}, {2.5f, -2.5f, 0.0f}, {2.5f, 2.5f, 0.0f}, {-2.5f, 2.5f, 0.0f}};
    floor_mesh.normals.values = {{0, 0, 1}, {0, 0, 1}, {0, 0, 1}, {0, 0, 1}};
    floor_mesh.triangles = {{0u, 1u, 2u}, {0u, 2u, 3u}};
    floor_mesh.material_slots = {m_emit_floor};
    floor_mesh.triangle_material_slots = {0u, 0u};
    floor_mesh.triangle_smooth = {0u, 0u};
    scene.geometries.emplace(GeometryId{60u}, std::move(floor_mesh));
    scene.instances.emplace(InstanceId{61u}, InstanceDesc{.name = "emit_floor_inst", .geometry = GeometryId{60u}});

    PhaseTreeGeometryDesc pt;
    pt.name = "indirect_sphere";
    pt.bounds_min = {-0.45f, -0.45f, -0.45f};
    pt.bounds_max = {0.45f, 0.45f, 0.45f};
    pt.material_slots = {m_pt_white, m_pt_white, m_pt_white, m_pt_white, m_pt_white, m_pt_white, m_pt_white, m_pt_white};
    pt.ops.push_back(make_sphere_op({0.0f, 0.0f, 0.0f}, 0.40f, 2u));
    scene.phasetree_geometries.emplace(GeometryId{62u}, std::move(pt));
    scene.instances.emplace(InstanceId{63u}, InstanceDesc{
        .name = "indirect_inst",
        .geometry = GeometryId{62u},
        .transform = make_translation(0.0f, 0.0f, 0.55f)});

    scene.cameras.emplace(CameraId{64u}, CameraDesc{
        .name = "bounce_cam",
        .projection = CameraProjection::perspective,
        .transform = make_look_at({0.0f, -1.6f, 0.25f}, {0.0f, 0.0f, 0.50f}, {0.0f, 0.0f, 1.0f}),
        .field_of_view = 42.0f * (kPi / 180.0f),
        .horizontal_field_of_view = 42.0f * (kPi / 180.0f),
        .sensor_fit = CameraSensorFit::vertical,
        .near_clip = 0.01f,
        .far_clip = 100.0f});
    scene.active_camera = CameraId{64u};

    const auto sink = render_snapshot(engine, scene, W, H, 32u, 2u, {
        {PassKind::combined, "combined", "", 4u},
        {PassKind::diffuse_direct, "diff_dir", "", 3u},
        {PassKind::diffuse_indirect, "diff_ind", "", 3u},
    });
    const auto *comb = sink.find(PassKind::combined);
    require(comb != nullptr, "case6 missing combined");

    // Inspect lower-center patch of sphere (bottom-left raster y=18..28 faces downward toward emissive floor)
    double sum_r = 0.0, sum_b = 0.0;
    int dark_self_hits = 0, cnt = 0;
    for (std::uint32_t y = 18u; y < 28u; ++y) {
        for (std::uint32_t x = 26u; x < 38u; ++x) {
            const std::size_t off = (static_cast<std::size_t>(y) * W + x) * 4u;
            const float r = comb->pixels[off + 0u];
            const float g = comb->pixels[off + 1u];
            const float b = comb->pixels[off + 2u];
            require(std::isfinite(r + g + b), "case6 NaN radiance");
            if (r < 0.05f) { ++dark_self_hits; }
            sum_r += r;
            sum_b += b;
            ++cnt;
        }
    }
    const double mean_r = sum_r / static_cast<double>(cnt);
    const double mean_b = sum_b / static_cast<double>(cnt);
    std::cout << "[Case 6 1-Bounce Indirect] underside_mean_R=" << mean_r
              << " underside_mean_B=" << mean_b
              << " dark_self_hits=" << dark_self_hits << "/" << cnt << "\n";
    require(mean_r > 0.40, "case6 expected strong warm bounce radiance on PhaseTree underside");
    require(mean_r > mean_b * 2.5, "case6 expected red-amber color bleeding from floor");
    require(dark_self_hits == 0, "case6 detected black self-intersection pixels on bounce rays");
}

// Case 7: Sculpt Press + Causal Variable-Thickness Coat (Experiment 01 regression)
void test_case7_sculpt_press_variable_coat(render::Engine &engine) {
    constexpr std::uint32_t W = 64u, H = 64u;
    constexpr float kSphereR = 0.25f;
    constexpr float kPressR = 0.06f;
    constexpr float kPressD = 0.006f;
    constexpr float kCoatT0 = 0.015f;
    constexpr float kPoolRatio = 0.30f;
    constexpr float kCamZ = 1.20f;

    auto run_variant = [&](bool with_press, bool with_coat, float pool_ratio) {
        SceneSnapshot scene;
        scene.revision = 1u;
        const MaterialId m_probe{1u}, m_bg{2u};
        scene.materials.emplace(m_probe, MaterialDesc{.name = "sculpt_probe", .shader = make_sculpt_probe_shader()});
        scene.materials.emplace(m_bg, MaterialDesc{.name = "bg", .shader = make_emission_shader({-1.0f, -1.0f, -1.0f}, 1.0f)});
        scene.world_shader = m_bg;

        PhaseTreeGeometryDesc pt;
        pt.name = "press_coat_sphere";
        pt.bounds_min = {-0.32f, -0.32f, -0.32f};
        pt.bounds_max = {0.32f, 0.32f, 0.32f};
        pt.surface_epsilon = 4.0e-5f;
        pt.normal_epsilon = 2.0e-4f;
        pt.max_steps = 256u;
        pt.refine_steps = 8u;
        pt.step_relaxation = 0.65f;
        pt.material_slots = {m_probe, m_probe, m_probe, m_probe, m_probe, m_probe, m_probe, m_probe};
        pt.ops.push_back(make_sphere_op({0.0f, 0.0f, 0.0f}, kSphereR, 3u));
        if (with_press) {
            PhaseTreeOpDesc press{};
            press.op_code = static_cast<std::uint32_t>(PhaseTreeOpCode::sculpt_press);
            press.p0 = {0.0f, 0.0f, kSphereR, kPressR};
            press.p1 = {0.0f, 0.0f, 1.0f, kPressD};
            press.p2 = {0.030f, 0.015f, 0.0f, 1.0f};
            pt.ops.push_back(press);
        }
        if (with_coat) {
            PhaseTreeOpDesc coat{};
            coat.op_code = static_cast<std::uint32_t>(PhaseTreeOpCode::pt_layered);
            coat.p0 = {0.0f, 0.0f, 0.0f, kCoatT0};
            coat.p1 = {pool_ratio, 0.0f, 0.0f, 0.0f};
            coat.aux = 2u;
            pt.ops.push_back(coat);
        }
        scene.phasetree_geometries.emplace(GeometryId{70u}, std::move(pt));
        scene.instances.emplace(InstanceId{71u}, InstanceDesc{.name = "press_inst", .geometry = GeometryId{70u}});

        scene.cameras.emplace(CameraId{72u}, CameraDesc{
            .name = "press_cam",
            .projection = CameraProjection::perspective,
            .transform = make_translation(0.0f, 0.0f, kCamZ),
            .field_of_view = 34.0f * (kPi / 180.0f),
            .horizontal_field_of_view = 34.0f * (kPi / 180.0f),
            .sensor_fit = CameraSensorFit::vertical,
            .near_clip = 0.01f,
            .far_clip = 100.0f});
        scene.active_camera = CameraId{72u};

        return render_snapshot(engine, scene, W, H, 1u, 0u, {
            {PassKind::combined, "combined", "", 4u},
            {PassKind::depth, "depth", "", 1u},
        });
    };

    const auto sink_blank0 = run_variant(false, false, 0.0f);
    const auto sink_blank1 = run_variant(true, false, 0.0f);
    const auto sink_coat_a = run_variant(true, true, 0.0f);
    const auto sink_coat_b = run_variant(true, true, kPoolRatio);

    // Center pixel (32, 32) is slightly off-axis by 0.5px (~0.005m); sample 2x2 center average
    auto sample_px = [&](const io::MemoryOutputSink &s, std::uint32_t x, std::uint32_t y) {
        const auto *c = s.find(PassKind::combined);
        const auto *d = s.find(PassKind::depth);
        require(c && d, "case7 missing combined/depth");
        const std::size_t idx = static_cast<std::size_t>(y) * W + x;
        return std::array<float, 4u>{
            d->pixels[idx],
            c->pixels[idx * 4u + 0u],
            c->pixels[idx * 4u + 1u],
            c->pixels[idx * 4u + 2u]};
    };

    const auto b0_c = sample_px(sink_blank0, 32u, 32u);
    const auto b1_c = sample_px(sink_blank1, 32u, 32u);
    const auto ca_c = sample_px(sink_coat_a, 32u, 32u);
    const auto cb_c = sample_px(sink_coat_b, 32u, 32u);

    // Outer pixel on sphere well outside kPressR (0.06m): x=44 -> ~0.13m off-axis (> 2*kPressR)
    const auto ca_out = sample_px(sink_coat_a, 44u, 32u);
    const auto cb_out = sample_px(sink_coat_b, 44u, 32u);

    // At x=32, y=32, press depth is ~99% of kPressD due to 0.5px offset
    const float blank_dent_m = b1_c[0] - b0_c[0];
    const float coat_pool_shift_m = ca_c[0] - cb_c[0];
    const float expected_pool_c = cb_c[1] * kPoolRatio;
    const float thick_diff_center = cb_c[2] - ca_c[2];
    const float thick_diff_outer = std::fabs(cb_out[2] - ca_out[2]);
    const float geom_diff_outer = std::fabs(cb_out[0] - ca_out[0]);

    std::cout << "[Case 7 Sculpt Press + Variable Coat] blank_dent=" << (blank_dent_m * 1000.0f) << "mm"
              << " sculpt_depth_c=" << (cb_c[1] * 1000.0f) << "mm"
              << " coat_shift_c=" << (coat_pool_shift_m * 1000.0f) << "mm"
              << " thick_diff_c=" << (thick_diff_center * 1000.0f) << "mm"
              << " thick_diff_out=" << (thick_diff_outer * 1000.0f) << "mm\n";

    require(std::fabs(blank_dent_m - b1_c[1]) < 2.0e-4f, "case7 bisque dent depth mismatch vs hf:sculpt_depth");
    require(b1_c[1] > kPressD * 0.90f && b1_c[1] <= kPressD + 1.0e-5f, "case7 center sculpt_depth out of range");
    require(std::fabs(ca_c[2] - kCoatT0) < 1.0e-6f, "case7 Branch A glaze_thickness not constant t0");
    require(std::fabs(thick_diff_center - expected_pool_c) < 1.0e-5f, "case7 Branch B glaze_thickness mismatch");
    require(std::fabs(coat_pool_shift_m - expected_pool_c) < 2.0e-4f, "case7 Branch B geometric surface shift mismatch");
    require(cb_out[1] == 0.0f && ca_out[1] == 0.0f, "case7 non-zero sculpt_depth outside press radius");
    require(thick_diff_outer < 1.0e-6f && geom_diff_outer < 1.0e-5f, "case7 non-zero coat diff outside press radius");
    require(std::fabs(cb_c[3] - 2.0f) < 0.01f, "case7 expected glaze phase 2 at center");
}

// Case 8: Brim Gesture Cross-Section Bend + Zero-Amp Identity + Equal-Thickness Coat + Zero SculptDepth (Exp 03A)
void test_case8_brim_gesture_bend_and_equal_coat(render::Engine &engine) {
    constexpr std::uint32_t W = 64u, H = 64u;
    constexpr float kTorusR = 0.2356f;
    constexpr float kTorusMinor = 0.018f;
    constexpr float kCoatT0 = 0.006f;
    constexpr float kDipY = -0.008f;
    constexpr float kLiftY = 0.003f;
    constexpr float kPinchR = -0.006f;

    auto make_ring_scene = [&](bool with_gesture, float dip, float lift, float pinch, bool with_coat) {
        SceneSnapshot scene;
        scene.revision = 1u;
        const MaterialId m_probe{1u}, m_bg{2u};
        scene.materials.emplace(m_probe, MaterialDesc{.name = "sculpt_probe", .shader = make_sculpt_probe_shader()});
        scene.materials.emplace(m_bg, MaterialDesc{.name = "bg", .shader = make_emission_shader({-1.0f, -1.0f, -1.0f}, 1.0f)});
        scene.world_shader = m_bg;

        PhaseTreeGeometryDesc pt;
        pt.name = "brim_ring";
        pt.bounds_min = {-0.32f, -0.08f, -0.32f};
        pt.bounds_max = {0.32f, 0.16f, 0.32f};
        pt.surface_epsilon = 4.0e-5f;
        pt.normal_epsilon = 2.0e-4f;
        pt.max_steps = 320u;
        pt.refine_steps = 8u;
        pt.step_relaxation = 0.62f;
        pt.material_slots = {m_probe, m_probe, m_probe, m_probe, m_probe, m_probe, m_probe, m_probe};

        if (with_gesture) {
            PhaseTreeOpDesc g_on{};
            g_on.op_code = static_cast<std::uint32_t>(PhaseTreeOpCode::sculpt_brim_gesture);
            g_on.p0 = {kTorusR, kTorusR - 0.040f, 0.0f, 0.035f};
            g_on.p1 = {dip, lift, 0.70f, 0.30f};
            g_on.p2 = {pinch, 1.0f, 1.80f, 0.0f};
            g_on.aux = 1u;
            pt.ops.push_back(g_on);
        }
        PhaseTreeOpDesc torus{};
        torus.op_code = static_cast<std::uint32_t>(PhaseTreeOpCode::torus);
        torus.combine_op = static_cast<std::uint32_t>(PhaseTreeCombineOp::pt_phase_smooth_over);
        torus.p0 = {0.0f, 0.065f, 0.0f, kTorusR};
        torus.p1 = {kTorusMinor, 0.0f, 0.0f, 0.0f};
        torus.p2 = {0.0f, 0.0f, 0.0f, 0.012f};
        torus.aux = 3u;
        pt.ops.push_back(torus);
        if (with_gesture) {
            PhaseTreeOpDesc g_off{};
            g_off.op_code = static_cast<std::uint32_t>(PhaseTreeOpCode::sculpt_brim_gesture);
            g_off.aux = 0u;
            pt.ops.push_back(g_off);
        }
        if (with_coat) {
            PhaseTreeOpDesc coat{};
            coat.op_code = static_cast<std::uint32_t>(PhaseTreeOpCode::pt_layered);
            coat.p0 = {0.0f, 0.0f, 0.0f, kCoatT0};
            coat.aux = 2u;
            pt.ops.push_back(coat);
        }

        // Convert Y-up object space to Psycles Z-up via Rx(+90 deg)
        Mat4f y2z{};
        for (auto &e : y2z.elements) { e = 0.0f; }
        y2z.elements[0u] = 1.0f;
        y2z.elements[6u] = 1.0f;
        y2z.elements[9u] = -1.0f;
        y2z.elements[15u] = 1.0f;
        scene.phasetree_geometries.emplace(GeometryId{80u}, std::move(pt));
        scene.instances.emplace(InstanceId{81u}, InstanceDesc{
            .name = "brim_inst", .geometry = GeometryId{80u}, .transform = y2z});

        // Straight-down orthographic-like top camera directly above front rim (x=0, y=0.065, z=+kTorusR -> Psycles (0, -kTorusR, 0.065))
        // Looking strictly along -Z (HF -Y) so depth difference directly measures vertical dy and coat thickness!
        scene.cameras.emplace(CameraId{82u}, CameraDesc{
            .name = "brim_top_cam",
            .projection = CameraProjection::perspective,
            .transform = make_translation(0.0f, -(kTorusR + pinch), 0.665f),
            .field_of_view = 12.0f * (kPi / 180.0f),
            .horizontal_field_of_view = 12.0f * (kPi / 180.0f),
            .sensor_fit = CameraSensorFit::vertical,
            .near_clip = 0.01f,
            .far_clip = 100.0f});
        scene.active_camera = CameraId{82u};

        return render_snapshot(engine, scene, W, H, 1u, 0u, {
            {PassKind::combined, "combined", "", 4u},
            {PassKind::depth, "depth", "", 1u},
        });
    };

    // 1. Zero-amplitude identity check against no-gesture baseline
    const auto sink_a0 = make_ring_scene(false, 0.0f, 0.0f, 0.0f, true);
    const auto sink_zero = make_ring_scene(true, 0.0f, 0.0f, 0.0f, true);
    const auto *d_a0 = sink_a0.find(PassKind::depth);
    const auto *d_zero = sink_zero.find(PassKind::depth);
    require(d_a0 && d_zero, "case8 missing depth");
    float max_zero_diff = 0.0f;
    for (std::size_t i = 0u; i < W * H; ++i) {
        max_zero_diff = std::max(max_zero_diff, std::fabs(d_a0->pixels[i] - d_zero->pixels[i]));
    }

    // 2. Bent bisque vs bent bisque + 6mm equal-thickness glaze at pinch center (dip=-8mm, pinch=-6mm)
    const auto sink_bent_bisque = make_ring_scene(true, kDipY, kLiftY, kPinchR, false);
    const auto sink_bent_glaze = make_ring_scene(true, kDipY, kLiftY, kPinchR, true);
    const auto *db = sink_bent_bisque.find(PassKind::depth);
    const auto *dg = sink_bent_glaze.find(PassKind::depth);
    const auto *cg = sink_bent_glaze.find(PassKind::combined);
    require(db && dg && cg, "case8 missing bent passes");

    const std::size_t mid = static_cast<std::size_t>(32u) * W + 32u;
    const float dip_measured_m = dg->pixels[mid] - d_a0->pixels[mid];
    const float coat_thick_m = db->pixels[mid] - dg->pixels[mid];
    const float sculpt_depth_c = cg->pixels[mid * 4u + 0u];
    const float glaze_t_attr = cg->pixels[mid * 4u + 1u];

    std::cout << "[Case 8 Brim Gesture] zero_amp_diff=" << (max_zero_diff * 1000.0f) << "mm"
              << " dip_center=" << (dip_measured_m * 1000.0f) << "mm"
              << " coat_thick=" << (coat_thick_m * 1000.0f) << "mm"
              << " sculpt_depth=" << (sculpt_depth_c * 1000.0f) << "mm\n";

    require(max_zero_diff < 1.0e-6f, "case8 zero-amplitude brim gesture drifted from A0");
    require(std::fabs(dip_measured_m - (-kDipY)) < 4.0e-4f, "case8 dip center vertical displacement mismatch");
    require(std::fabs(coat_thick_m - kCoatT0) < 3.5e-4f, "case8 equal-thickness 6mm glaze error too large on bent rim");
    require(sculpt_depth_c == 0.0f, "case8 brim gesture must NEVER write into hf:sculpt_depth");
    require(std::fabs(glaze_t_attr - kCoatT0) < 1.0e-6f, "case8 glaze thickness attribute mismatch");
}

// Case 9: Root-Groove Ring Independent Depth Field + Underside Rejection (Exp 03B)
void test_case9_groove_ring_field(render::Engine &engine) {
    constexpr std::uint32_t W = 64u, H = 64u;
    SceneSnapshot scene;
    scene.revision = 1u;
    const MaterialId m_grv{1u}, m_bg{2u};
    {
        ShaderGraph g;
        const auto a_gd = g.add_node(node_type::attribute, "GD");
        const auto a_sd = g.add_node(node_type::attribute, "SD");
        const auto a_ph = g.add_node(node_type::attribute, "PH");
        const auto comb = g.add_node(node_type::combine_color, "Pack");
        const auto em = g.add_node(node_type::emission, "Out");
        require(g.set_property(a_gd, "Attribute", SocketValue::string("hf:groove_depth")) &&
                g.set_property(a_sd, "Attribute", SocketValue::string("hf:sculpt_depth")) &&
                g.set_property(a_ph, "Attribute", SocketValue::string("hf:phase_id")) &&
                g.connect({a_gd, "Fac"}, comb, "R") &&
                g.connect({a_sd, "Fac"}, comb, "G") &&
                g.connect({a_ph, "Fac"}, comb, "B") &&
                g.connect({comb, "Color"}, em, "Color") &&
                g.set_input(em, "Strength", SocketValue::floating(1.0f)),
                "case9 shader");
        g.set_root(ShaderDomain::surface, OutputRef{em, "Closure"});
        scene.materials.emplace(m_grv, MaterialDesc{.name = "grv_probe", .shader = std::move(g)});
    }
    scene.materials.emplace(m_bg, MaterialDesc{.name = "bg", .shader = make_emission_shader({-1.0f, -1.0f, -1.0f}, 1.0f)});
    scene.world_shader = m_bg;

    // Flat disk with an axisymmetric groove carved by subtracted torus at r=0.14m, y=0.08m
    PhaseTreeGeometryDesc pt;
    pt.name = "groove_disk";
    pt.bounds_min = {-0.25f, 0.0f, -0.25f};
    pt.bounds_max = {0.25f, 0.12f, 0.25f};
    pt.surface_epsilon = 4.0e-5f;
    pt.normal_epsilon = 2.0e-4f;
    pt.max_steps = 256u;
    pt.refine_steps = 8u;
    pt.step_relaxation = 0.65f;
    pt.material_slots = {m_grv, m_grv, m_grv, m_grv, m_grv, m_grv, m_grv, m_grv};

    // Bisque disk y in [0.02, 0.08]
    PhaseTreeOpDesc disk{};
    disk.op_code = static_cast<std::uint32_t>(PhaseTreeOpCode::rounded_cone);
    disk.combine_op = static_cast<std::uint32_t>(PhaseTreeCombineOp::pt_over);
    disk.p0 = {0.0f, 0.05f, 0.0f, 0.03f};
    disk.p1 = {0.22f, 0.22f, 0.0f, 0.0f};
    disk.aux = 3u;
    pt.ops.push_back(disk);

    // Subtract torus centered at r=0.14, y=0.08, minor=0.012 -> groove trough at y=0.068 (12mm deep!)
    PhaseTreeOpDesc sub_t{};
    sub_t.op_code = static_cast<std::uint32_t>(PhaseTreeOpCode::torus);
    sub_t.combine_op = static_cast<std::uint32_t>(PhaseTreeCombineOp::csg_subtract);
    sub_t.p0 = {0.0f, 0.08f, 0.0f, 0.14f};
    sub_t.p1 = {0.012f, 0.0f, 0.0f, 0.0f};
    sub_t.aux = 3u;
    pt.ops.push_back(sub_t);

    // 6-knot ring with lips at (r_in=0.128, y=0.08) -> (r_out=0.152, y=0.08)
    for (int chunk = 0; chunk < 2; ++chunk) {
        PhaseTreeOpDesc gop{};
        gop.op_code = static_cast<std::uint32_t>(PhaseTreeOpCode::sculpt_groove_ring);
        gop.mat_id = 3u;
        gop.aux = static_cast<std::uint32_t>(chunk * 3) | (6u << 16u);
        gop.p0 = {0.128f, 0.08f, 0.152f, 0.08f};
        gop.p1 = {0.128f, 0.08f, 0.152f, 0.08f};
        gop.p2 = {0.128f, 0.08f, 0.152f, 0.08f};
        pt.ops.push_back(gop);
    }

    Mat4f y2z{};
    for (auto &e : y2z.elements) { e = 0.0f; }
    y2z.elements[0u] = 1.0f;
    y2z.elements[6u] = 1.0f;
    y2z.elements[9u] = -1.0f;
    y2z.elements[15u] = 1.0f;
    scene.phasetree_geometries.emplace(GeometryId{90u}, std::move(pt));
    scene.instances.emplace(InstanceId{91u}, InstanceDesc{
        .name = "groove_inst", .geometry = GeometryId{90u}, .transform = y2z});

    // Camera looking straight down at (0, -0.14, 0.08) in Z-up (= HF (0, 0.08, 0.14))
    scene.cameras.emplace(CameraId{92u}, CameraDesc{
        .name = "grv_top_cam",
        .projection = CameraProjection::perspective,
        .transform = make_translation(0.0f, -0.14f, 0.48f),
        .field_of_view = 16.0f * (kPi / 180.0f),
        .horizontal_field_of_view = 16.0f * (kPi / 180.0f),
        .sensor_fit = CameraSensorFit::vertical,
        .near_clip = 0.01f,
        .far_clip = 100.0f});
    scene.active_camera = CameraId{92u};

    const auto sink_top = render_snapshot(engine, scene, W, H, 1u, 0u, {
        {PassKind::combined, "combined", "", 4u},
    });
    const auto *ct = sink_top.find(PassKind::combined);
    require(ct != nullptr, "case9 missing top combined");
    const std::size_t mid = static_cast<std::size_t>(32u) * W + 32u;
    const float top_gd = ct->pixels[mid * 4u + 0u];
    const float top_sd = ct->pixels[mid * 4u + 1u];
    // Pixel well outside groove (y=4 -> ~0.048m off center -> r=0.188m > 0.152m)
    const float out_gd = ct->pixels[(4u * W + 32u) * 4u + 0u];

    // Also inspect underside from below (must be rejected -> groove_depth == 0!)
    scene.cameras.at(CameraId{92u}).transform =
        make_look_at({0.0f, -0.14f, -0.35f}, {0.0f, -0.14f, 0.02f}, {0.0f, 1.0f, 0.0f});
    scene.revision += 1u;
    const auto sink_bot = render_snapshot(engine, scene, W, H, 1u, 0u, {
        {PassKind::combined, "combined", "", 4u},
    });
    const auto *cb = sink_bot.find(PassKind::combined);
    require(cb != nullptr, "case9 missing bot combined");
    const float bot_gd = cb->pixels[mid * 4u + 0u];

    std::cout << "[Case 9 Groove Ring Field] trough_gd=" << (top_gd * 1000.0f) << "mm"
              << " outer_gd=" << (out_gd * 1000.0f) << "mm"
              << " underside_gd=" << (bot_gd * 1000.0f) << "mm"
              << " sculpt_depth=" << (top_sd * 1000.0f) << "mm\n";
    require(std::fabs(top_gd - 0.012f) < 3.0e-4f, "case9 trough groove_depth expected ~12mm");
    require(out_gd == 0.0f, "case9 groove_depth must be 0 outside lips");
    require(bot_gd == 0.0f, "case9 groove_depth must reject brim underside");
    require(top_sd == 0.0f, "case9 groove ring must not touch hf:sculpt_depth");
}

// Case 10: Layered Glaze Brittle Fracture + Sidewall Profile + Island + Dense-Step Oracle (Exp 04)
void test_case10_glaze_fracture(render::Engine &engine) {
    constexpr std::uint32_t W = 64u, H = 64u;
    constexpr float kGlazeT = 0.006f;

    auto make_fracture_slab_pt = [](bool with_fracture, float a_bot, float b_knee,
                                    bool with_spall, float chamfer_c, bool with_island,
                                    float step_relax, std::uint32_t max_steps, std::uint32_t refine_steps) {
        PhaseTreeGeometryDesc pt;
        pt.name = "fracture_slab";
        pt.bounds_min = {-0.14f, -0.02f, -0.14f};
        pt.bounds_max = {0.14f, 0.04f, 0.14f};
        pt.surface_epsilon = 4.0e-5f;
        pt.normal_epsilon = 2.0e-4f;
        pt.max_steps = max_steps;
        pt.refine_steps = refine_steps;
        pt.step_relaxation = step_relax;

        // Bisque slab: y in [-0.01, +0.01] (top surface at y = +0.010, glaze top at y = +0.016)
        PhaseTreeOpDesc slab{};
        slab.op_code = static_cast<std::uint32_t>(PhaseTreeOpCode::rounded_box);
        slab.combine_op = static_cast<std::uint32_t>(PhaseTreeCombineOp::pt_over);
        slab.p0 = {0.0f, 0.0f, 0.0f, 0.0f};
        slab.p1 = {0.10f, 0.010f, 0.10f, 0.001f};
        slab.aux = 3u;
        pt.ops.push_back(slab);

        PhaseTreeOpDesc coat{};
        coat.op_code = static_cast<std::uint32_t>(PhaseTreeOpCode::pt_layered);
        coat.p0 = {0.0f, 0.0f, 0.0f, kGlazeT};
        coat.aux = 2u;
        pt.ops.push_back(coat);

        if (with_fracture) {
            // Replacement window W: square [-0.055, +0.055]^2
            // Opening polygon P_clay: angular pentagon centered near (0, 0), radius ~0.032m
            // Optional residual island: small diamond at (0.0, 0.0) of half-width 0.008m
            const std::uint32_t n_win_v = 4u, n_poly_v = 5u, n_isl_v = with_island ? 4u : 0u;
            const std::uint32_t n_win_ops = 1u, n_poly_ops = 2u, n_isl_ops = with_island ? 1u : 0u;
            const std::uint32_t total_data = 1u + n_win_ops + n_poly_ops + n_isl_ops;

            PhaseTreeOpDesc hdr{};
            hdr.op_code = static_cast<std::uint32_t>(PhaseTreeOpCode::sculpt_glaze_fracture);
            hdr.combine_op = total_data;
            hdr.mat_id = 3u | (n_win_v << 4u) | (n_poly_v << 12u) | (n_isl_v << 20u);
            hdr.aux = n_win_ops | (n_poly_ops << 8u) | (n_isl_ops << 16u) | (1u << 31u);
            hdr.p0 = {1.0f, 0.0f, 0.0f, 1.0f}; // u = x, v = z
            hdr.p1 = {0.008f, 0.4f, chamfer_c, -0.02f};
            hdr.p2 = {-0.068f, 0.068f, -0.068f, 0.068f};
            pt.ops.push_back(hdr);

            PhaseTreeOpDesc scfg{};
            scfg.op_code = static_cast<std::uint32_t>(PhaseTreeOpCode::sculpt_glaze_fracture);
            scfg.p2[0] = a_bot * 0.8f;
            scfg.p2[1] = b_knee * 0.8f;
            if (with_spall) {
                // Spall wedge on the back horizontal edge (-0.025, -0.028) -> (+0.025, -0.028), normal (0, -1) into glaze
                scfg.p0 = {-0.012f, -0.028f, 0.012f, -0.028f};
                scfg.p1 = {0.0f, -1.0f, 0.0016f, 0.40f};
                scfg.p2[2] = b_knee;
                scfg.p2[3] = 1.0f;
            }
            pt.ops.push_back(scfg);

            // Window 4 verts packed in 1 op
            PhaseTreeOpDesc wop{};
            wop.op_code = static_cast<std::uint32_t>(PhaseTreeOpCode::sculpt_glaze_fracture);
            wop.p0 = {-0.055f, -0.055f, 0.055f, -0.055f};
            wop.p1 = {0.055f, 0.055f, -0.055f, 0.055f};
            pt.ops.push_back(wop);

            // Main opening polygon (5 verts in 2 ops; negative inside = chipped clay!)
            PhaseTreeOpDesc pop0{};
            pop0.op_code = static_cast<std::uint32_t>(PhaseTreeOpCode::sculpt_glaze_fracture);
            pop0.p0 = {-0.032f, -0.028f, a_bot, b_knee};
            pop0.p1 = {0.032f, -0.028f, a_bot, b_knee};
            pop0.p2 = {0.036f, 0.012f, a_bot, b_knee};
            pt.ops.push_back(pop0);

            PhaseTreeOpDesc pop1{};
            pop1.op_code = static_cast<std::uint32_t>(PhaseTreeOpCode::sculpt_glaze_fracture);
            pop1.p0 = {0.004f, 0.034f, a_bot, b_knee};
            pop1.p1 = {-0.034f, 0.018f, a_bot, b_knee};
            pt.ops.push_back(pop1);

            if (with_island) {
                PhaseTreeOpDesc iop{};
                iop.op_code = static_cast<std::uint32_t>(PhaseTreeOpCode::sculpt_glaze_fracture);
                iop.p0 = {-0.009f, -0.002f, 0.001f, -0.009f};
                iop.p1 = {0.010f, 0.002f, -0.001f, 0.009f};
                pt.ops.push_back(iop);
            }
        }

        // Underlying PT_VORONOI_CHIP (inactive far outside slab unless fracture overrides inside W)
        PhaseTreeOpDesc chip{};
        chip.op_code = static_cast<std::uint32_t>(PhaseTreeOpCode::pt_voronoi_chip);
        chip.p0 = {0.0f, 0.015f, 0.0f, 0.005f}; // tiny sphere when no fracture
        chip.p1 = {8.0f, 0.02f, 1.0f, 2.0f};    // flake mode, thresh=0.02 -> n_fl > 0.02 -> unchipped outside W!
        chip.aux = 2u;
        pt.ops.push_back(chip);
        return pt;
    };

    Mat4f y2z{};
    for (auto &e : y2z.elements) { e = 0.0f; }
    y2z.elements[0u] = 1.0f;
    y2z.elements[6u] = 1.0f;
    y2z.elements[9u] = -1.0f;
    y2z.elements[15u] = 1.0f;

    auto run_probe = [&](PhaseTreeGeometryDesc pt, const Mat4f &cam_xf, float fov_deg) {
        SceneSnapshot scene;
        scene.revision = 1u;
        const MaterialId m_probe{1u}, m_bg{2u};
        scene.materials.emplace(m_probe, MaterialDesc{.name = "phase_probe", .shader = make_phase_probe_shader()});
        scene.materials.emplace(m_bg, MaterialDesc{.name = "bg", .shader = make_emission_shader({-1.0f, -1.0f, -1.0f}, 1.0f)});
        scene.world_shader = m_bg;
        pt.material_slots = {m_probe, m_probe, m_probe, m_probe, m_probe, m_probe, m_probe, m_probe};
        scene.phasetree_geometries.emplace(GeometryId{100u}, std::move(pt));
        scene.instances.emplace(InstanceId{101u}, InstanceDesc{.name = "frac_inst", .geometry = GeometryId{100u}, .transform = y2z});
        scene.cameras.emplace(CameraId{102u}, CameraDesc{
            .name = "frac_cam",
            .projection = CameraProjection::perspective,
            .transform = cam_xf,
            .field_of_view = fov_deg * (kPi / 180.0f),
            .horizontal_field_of_view = fov_deg * (kPi / 180.0f),
            .sensor_fit = CameraSensorFit::vertical,
            .near_clip = 0.001f,
            .far_clip = 100.0f});
        scene.active_camera = CameraId{102u};
        return render_snapshot(engine, scene, W, H, 1u, 0u, {
            {PassKind::combined, "combined", "", 4u},
            {PassKind::depth, "depth", "", 1u},
            {PassKind::geometric_normal, "gn", "", 3u},
        });
    };

    // 1. Orthogonal top-down check: intact exterior (y=0.016, ph=2), exposed bisque (y=0.010, ph=3), island (y=0.016, ph=2)
    const Mat4f ortho_cam = make_translation(0.0f, 0.0f, 0.416f);
    const auto sink_base = run_probe(make_fracture_slab_pt(false, 0.0f, 0.0f, false, 0.0f, false, 0.62f, 384u, 8u), ortho_cam, 22.0f);
    const auto sink_b3 = run_probe(make_fracture_slab_pt(true, -0.0015f, -0.0012f, true, 0.00025f, true, 0.62f, 384u, 8u), ortho_cam, 22.0f);
    const auto *d_base = sink_base.find(PassKind::depth);
    const auto *d_b3 = sink_b3.find(PassKind::depth);
    const auto *c_b3 = sink_b3.find(PassKind::combined);
    require(d_base && d_b3 && c_b3, "case10 missing ortho passes");

    // Corner pixel (4, 4) is outside W -> must match unfractured baseline bit-closely!
    const float ext_diff_mm = std::fabs(d_b3->pixels[4u * W + 4u] - d_base->pixels[4u * W + 4u]) * 1000.0f;
    // Center pixel (32, 32) hits residual island -> glaze phase 2 at top height (d ~ 0.400m)!
    const std::size_t idx_isl = 32u * W + 32u;
    const float isl_phase = c_b3->pixels[idx_isl * 4u + 0u];
    const float isl_step_mm = (d_b3->pixels[idx_isl] - d_base->pixels[idx_isl]) * 1000.0f;
    // Exposed bisque pixel (42, 32) (~17mm off center, inside opening outside island) -> bisque phase 3, step == +6.0mm!
    const std::size_t idx_clay = 32u * W + 42u;
    const float clay_phase = c_b3->pixels[idx_clay * 4u + 0u];
    const float clay_step_mm = (d_b3->pixels[idx_clay] - d_base->pixels[idx_clay]) * 1000.0f;

    // 2. Grazing 15-deg elevation check: Standard sphere-tracing vs Dense-Step Oracle (relax=0.10, max=2048, refine=12)
    // Camera in front (+Z HF => -Y Psycles) at low elevation looking directly at back sloped/spalled wall + island!
    const Mat4f graze_cam = make_look_at({0.0f, -0.18f, 0.058f}, {0.0f, 0.025f, 0.013f}, {0.0f, 0.0f, 1.0f});
    const auto sink_std = run_probe(make_fracture_slab_pt(true, -0.0015f, -0.0012f, true, 0.00025f, true, 0.62f, 384u, 8u), graze_cam, 24.0f);
    const auto sink_ora = run_probe(make_fracture_slab_pt(true, -0.0015f, -0.0012f, true, 0.00025f, true, 0.10f, 2048u, 12u), graze_cam, 24.0f);
    const auto *ds = sink_std.find(PassKind::depth);
    const auto *d_o = sink_ora.find(PassKind::depth);
    const auto *cs = sink_std.find(PassKind::combined);
    const auto *co = sink_ora.find(PassKind::combined);
    require(ds && d_o && cs && co, "case10 missing grazing passes");

    int missed_hits = 0, wrong_phase = 0;
    float max_hit_err_mm = 0.0f;
    for (std::size_t i = 0u; i < W * H; ++i) {
        const float ph_s = cs->pixels[i * 4u + 0u];
        const float ph_o = co->pixels[i * 4u + 0u];
        if ((ph_o >= 0.0f) != (ph_s >= 0.0f)) {
            ++missed_hits;
        } else if (ph_o >= 0.0f) {
            if (std::fabs(ph_s - ph_o) > 0.25f) { ++wrong_phase; }
            max_hit_err_mm = std::max(max_hit_err_mm, std::fabs(ds->pixels[i] - d_o->pixels[i]) * 1000.0f);
        }
    }

    // 3. Interior-start ray inside glaze shooting toward the sloped/spalled back fracture wall
    // Inside glaze at HF (0, 0.013, -0.042) -> Psycles (0, +0.042, 0.013), looking toward +Z HF (-Y Psycles)
    const Mat4f inside_cam = make_look_at({0.0f, 0.042f, 0.013f}, {0.0f, 0.0f, 0.013f}, {0.0f, 0.0f, 1.0f});
    const auto sink_in_std = run_probe(make_fracture_slab_pt(true, -0.0015f, -0.0012f, true, 0.00025f, true, 0.62f, 384u, 8u), inside_cam, 20.0f);
    const auto sink_in_ora = run_probe(make_fracture_slab_pt(true, -0.0015f, -0.0012f, true, 0.00025f, true, 0.10f, 2048u, 12u), inside_cam, 20.0f);
    const auto *dis = sink_in_std.find(PassKind::depth);
    const auto *dio = sink_in_ora.find(PassKind::depth);
    const std::size_t mid = 32u * W + 32u;
    const float inside_err_mm = std::fabs(dis->pixels[mid] - dio->pixels[mid]) * 1000.0f;

    // 4. Shadow & 1-bounce lighting sanity (area light from grazing side across fractured wall onto exposed bisque)
    SceneSnapshot lit_scene;
    lit_scene.revision = 1u;
    const MaterialId m_clay{1u}, m_bg_lit{2u};
    lit_scene.materials.emplace(m_clay, MaterialDesc{.name = "clay", .shader = make_diffuse_shader({0.65f, 0.65f, 0.65f})});
    lit_scene.materials.emplace(m_bg_lit, MaterialDesc{.name = "bg", .shader = make_emission_shader({0.05f, 0.05f, 0.05f}, 1.0f)});
    lit_scene.world_shader = m_bg_lit;
    auto pt_lit = make_fracture_slab_pt(true, -0.0015f, -0.0012f, true, 0.00025f, true, 0.62f, 384u, 8u);
    pt_lit.material_slots = {m_clay, m_clay, m_clay, m_clay, m_clay, m_clay, m_clay, m_clay};
    lit_scene.phasetree_geometries.emplace(GeometryId{110u}, std::move(pt_lit));
    lit_scene.instances.emplace(InstanceId{111u}, InstanceDesc{.name = "lit_frac", .geometry = GeometryId{110u}, .transform = y2z});
    LightDesc sun{};
    sun.name = "raking_light";
    sun.type = LightType::point;
    sun.transform = make_translation(0.0f, -0.35f, 0.14f);
    sun.size = 0.02f;
    sun.is_sphere = true;
    sun.color = {1.0f, 1.0f, 1.0f};
    sun.power = 6.0f;
    sun.cast_shadow = true;
    lit_scene.lights.emplace(LightId{112u}, sun);
    lit_scene.cameras.emplace(CameraId{113u}, CameraDesc{
        .name = "lit_cam",
        .projection = CameraProjection::perspective,
        .transform = graze_cam,
        .field_of_view = 24.0f * (kPi / 180.0f),
        .horizontal_field_of_view = 24.0f * (kPi / 180.0f),
        .sensor_fit = CameraSensorFit::vertical,
        .near_clip = 0.001f,
        .far_clip = 100.0f});
    lit_scene.active_camera = CameraId{113u};
    const auto sink_lit = render_snapshot(engine, lit_scene, W, H, 16u, 2u, {{PassKind::combined, "combined", "", 4u}});
    const auto *clit = sink_lit.find(PassKind::combined);
    int nan_or_black_spikes = 0;
    for (std::size_t i = 0u; i < W * H; ++i) {
        const float r = clit->pixels[i * 4u + 0u];
        const float g = clit->pixels[i * 4u + 1u];
        const float b = clit->pixels[i * 4u + 2u];
        if (!std::isfinite(r + g + b) || r < 0.0f || g < 0.0f || b < 0.0f) { ++nan_or_black_spikes; }
    }

    std::cout << "[Case 10 Glaze Fracture] ext_diff=" << ext_diff_mm << "mm"
              << " clay_step=" << clay_step_mm << "mm (ph=" << clay_phase << ")"
              << " isl_step=" << isl_step_mm << "mm (ph=" << isl_phase << ")"
              << " graze_missed=" << missed_hits << " graze_wrong_ph=" << wrong_phase
              << " graze_max_err=" << max_hit_err_mm << "mm"
              << " inside_err=" << inside_err_mm << "mm"
              << " lit_bad=" << nan_or_black_spikes << "\n";

    require(ext_diff_mm < 1.0e-4f, "case10 exterior outside window W drifted from baseline");
    require(std::fabs(clay_phase - 3.0f) < 0.01f, "case10 exposed clay must be bisque phase 3");
    require(std::fabs(clay_step_mm - 6.0f) < 0.15f, "case10 exposed bisque depth must preserve exact 6mm glaze step");
    require(std::fabs(isl_phase - 2.0f) < 0.01f && std::fabs(isl_step_mm) < 0.10f, "case10 residual island must stay intact glaze");
    require(missed_hits == 0, "case10 grazing oracle detected missed hits");
    require(wrong_phase == 0, "case10 grazing oracle detected wrong phase");
    require(max_hit_err_mm < 0.10f, "case10 grazing oracle hit error too large");
    require(inside_err_mm < 0.10f, "case10 interior-start ray error too large");
    require(nan_or_black_spikes == 0, "case10 shadow/bounce render produced NaN or negative spikes");
}

} // namespace

int main(int argc, char **argv) {
    try {
        const std::string backend = argc > 1 ? std::string{argv[1]} : std::string{"cuda"};
        luisa::compute::Context ctx{argv[0]};
        auto device = ctx.create_device(backend);
        render::EngineConfig cfg{};
        render::Engine engine{device, cfg};

        std::cout << "=== Psycles x PhaseTree 10-Case GPU Regression (" << backend << ") ===\n";
        test_case1_analytic_sphere(engine);
        test_case2_thin_shell(engine);
        test_case3_grazing_rays(engine);
        test_case4_interior_ray_start(engine);
        test_case5_shadows(engine);
        test_case6_indirect_bounce(engine);
        test_case7_sculpt_press_variable_coat(engine);
        test_case8_brim_gesture_bend_and_equal_coat(engine);
        test_case9_groove_ring_field(engine);
        test_case10_glaze_fracture(engine);
        std::cout << "=== ALL 10 PHASETREE REGRESSION CASES PASSED (" << backend << ") ===\n";
        return 0;
    } catch (const std::exception &e) {
        std::cerr << "PHASETREE TEST FAILED: " << e.what() << "\n";
        return 1;
    }
}
