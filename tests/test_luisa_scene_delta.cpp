#include <psycles/compiler/graph/core_nodes.h>
#include <psycles/scene/render.h>
#include <psycles/scene/scene.h>
#include <psycles/io/image.h>
#include <psycles/render/schedule/renderer.h>

#include <array>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include <luisa/runtime/context.h>

namespace {

using namespace psycles::contract;
using namespace psycles::compiler;
using namespace psycles::luisa_backend;
using psycles::Mat4f;
using psycles::Vec3f;

void expect(bool condition, const std::string &message) {
    if (!condition) {
        std::cerr << "test_luisa_scene_delta FAIL: " << message << std::endl;
        throw std::runtime_error{message};
    }
}

[[nodiscard]] Mat4f make_translation(float x, float y, float z) noexcept {
    Mat4f m;
    m.elements[12u] = x;
    m.elements[13u] = y;
    m.elements[14u] = z;
    return m;
}

[[nodiscard]] CameraDesc make_camera(float x, float y, float z) noexcept {
    CameraDesc cam;
    cam.name = "Camera";
    cam.projection = CameraProjection::perspective;
    cam.transform.elements = {
        1.0f, 0.0f, 0.0f, 0.0f,
        0.0f, 0.0f, 1.0f, 0.0f,
        0.0f, -1.0f, 0.0f, 0.0f,
        x, y, z, 1.0f};
    cam.field_of_view = 0.78539816f;
    return cam;
}

[[nodiscard]] ShaderGraph make_diffuse_shader(Vec3f color) {
    ShaderGraph g;
    const auto diff = g.add_node(node_type::diffuse_bsdf, "Diffuse");
    expect(g.set_input(diff, "Color", SocketValue::color(color)),
           "set diffuse color failed");
    expect(g.set_input(diff, "Roughness", SocketValue::floating(0.3f)),
           "set diffuse roughness failed");
    g.set_root(ShaderDomain::surface,
               OutputRef{.node = diff, .socket = "Closure"});
    return g;
}

[[nodiscard]] ShaderGraph make_world_shader(Vec3f color) {
    ShaderGraph g;
    const auto bg = g.add_node(node_type::background, "Bg");
    expect(g.set_input(bg, "Color", SocketValue::color(color)),
           "set bg color failed");
    expect(g.set_input(bg, "Strength", SocketValue::floating(1.0f)),
           "set bg strength failed");
    g.set_root(ShaderDomain::surface,
               OutputRef{.node = bg, .socket = "Closure"});
    return g;
}

struct ImageStats {
    double mean_r{};
    double mean_g{};
    double mean_b{};
};

[[nodiscard]] std::vector<float> render_frame(
    RenderSession &session,
    const RenderSettings &settings) {
    psycles::io::MemoryOutputSink sink;
    const auto spp = 8u;
    expect(session.render_samples(
               SampleRange{.first = 0u, .count = spp, .offset = 0u, .total = spp},
               sink),
           "render_samples failed");
    const auto *combined = sink.find(PassKind::combined);
    expect(combined != nullptr, "Combined pass missing");
    expect(combined->extent.width == settings.full_extent.width &&
               combined->extent.height == settings.full_extent.height,
           "rendered extent mismatch");
    for (const float v : combined->pixels) {
        expect(std::isfinite(v), "non-finite pixel in render");
    }
    return combined->pixels;
}

[[nodiscard]] ImageStats compute_stats(const std::vector<float> &rgba) {
    const std::size_t n = rgba.size() / 4u;
    ImageStats st{};
    for (std::size_t i = 0u; i < n; ++i) {
        st.mean_r += rgba[i * 4u + 0u];
        st.mean_g += rgba[i * 4u + 1u];
        st.mean_b += rgba[i * 4u + 2u];
    }
    st.mean_r /= static_cast<double>(n);
    st.mean_g /= static_cast<double>(n);
    st.mean_b /= static_cast<double>(n);
    return st;
}

[[nodiscard]] double mean_abs_diff(const std::vector<float> &a,
                                   const std::vector<float> &b) {
    expect(a.size() == b.size(), "frame sizes differ");
    double sum = 0.0;
    const std::size_t n = a.size() / 4u;
    for (std::size_t i = 0u; i < n; ++i) {
        sum += std::abs(a[i * 4u + 0u] - b[i * 4u + 0u]) +
               std::abs(a[i * 4u + 1u] - b[i * 4u + 1u]) +
               std::abs(a[i * 4u + 2u] - b[i * 4u + 2u]);
    }
    return sum / static_cast<double>(n * 3u);
}

// Exercise the incremental validator against a full check of the same final state.
// Keep the renderer fixture independent of the destructive cases below.
void check_incremental_validation(SceneDatabase db) {
    const GeometryId geom{1u};
    const InstanceId inst{1u};
    const LightId key{1u};
    const CameraId cam{1u};
    const auto &s = db.snapshot();
    const auto *positions = s.geometries.at(geom).positions.data();
    const auto *triangles = s.geometries.at(geom).triangles.data();
    const auto apply = [&](const SceneDelta &d, bool valid) {
        const auto revision = s.revision;
        const auto *old_camera = &s.cameras.at(cam);
        const auto *old_light = &s.lights.at(key);
        const auto *old_instance = &s.instances.at(inst);
        const auto world = s.world_shader;
        SceneDatabase reference{s};
        const auto expected = reference.apply(d);
        const auto result = db.apply(d);
        expect(result.committed == valid && expected.committed == valid &&
                   result.revision == expected.revision && result.changes == expected.changes &&
                   result.diagnostics.size() == expected.diagnostics.size(),
               "delta validation and full validation disagree");
        for (std::size_t i = 0; i < result.diagnostics.size(); ++i) {
            expect(result.diagnostics[i].code == expected.diagnostics[i].code &&
                       result.diagnostics[i].message == expected.diagnostics[i].message,
                   "incremental diagnostic changed");
        }
        expect(s.revision == revision + (valid ? 1u : 0u) &&
                   positions == s.geometries.at(geom).positions.data() &&
                   triangles == s.geometries.at(geom).triangles.data(),
               "a delta replaced untouched geometry or advanced the wrong revision");
        if (!valid) {
            expect(!result.diagnostics.empty() && result.changes == 0u &&
                       old_camera == &s.cameras.at(cam) && old_light == &s.lights.at(key) &&
                       old_instance == &s.instances.at(inst) && world == s.world_shader &&
                       s.active_camera == cam && !s.environment,
                   "failed batch published partial edits");
        }
    };

    auto moving = s.instances.at(inst);
    moving.transform = make_translation(1.0f, 2.0f, 3.0f);
    auto light = s.lights.at(key);
    light.power = 37.0f;
    auto camera = make_camera(1.0f, -4.0f, 0.0f);
    SceneDelta good{.base_revision = s.revision};
    good.emplace<RemoveInstance>(inst);
    good.emplace<UpsertInstance>(inst, moving);
    good.emplace<UpsertLight>(key, light);
    good.emplace<UpsertCamera>(cam, camera);
    apply(good, true);
    expect(s.instances.at(inst).transform.elements[12u] == 1.0f &&
               s.cameras.at(cam).transform.elements[13u] == -4.0f && s.lights.at(key).power == 37.0f,
           "valid transform, camera and lighting updates did not reach the snapshot");
    apply(good, false); // stale
    auto part = std::make_shared<InstancedPartitionSet>();
    part->templates.push_back({inst, geom});
    SceneDelta layout{.base_revision = s.revision};
    layout.emplace<SetPartitionedInstances>(part);
    apply(layout, true);

    SceneDelta batch{.base_revision = s.revision};
    batch.emplace<UpsertLight>(key, s.lights.at(key));
    batch.emplace<UpsertCamera>(cam, make_camera(5.0f, -2.0f, 0.0f));
    batch.emplace<UpsertInstance>(inst, moving);
    batch.emplace<SetWorldShader>(std::nullopt);
    const auto reject = [&](auto command) {
        auto invalid = batch;
        invalid.commands.emplace_back(std::move(command));
        apply(invalid, false);
    };
    moving.geometry = GeometryId{99u};
    reject(UpsertInstance{inst, moving});
    moving.geometry = geom;
    moving.material_overrides = {MaterialId{99u}};
    reject(UpsertInstance{inst, moving});
    camera.near_clip = -1.0f;
    reject(UpsertCamera{cam, camera});
    light.size = -1.0f;
    reject(UpsertLight{key, light});
    reject(RemoveCamera{cam});
    reject(RemoveGeometry{geom});
    reject(RemoveInstance{inst}); // partition template still references it
    reject(RemoveMaterial{MaterialId{1u}});
    reject(SetEnvironment{EnvironmentDesc{}});
    auto broken = s.geometries.at(geom);
    broken.positions.clear();
    reject(UpsertGeometry{geom, broken});

    auto imported = s;
    imported.geometries.at(geom) = broken;
    SceneDatabase untrusted{std::move(imported)};
    expect(!untrusted.apply(batch).committed, "first delta trusted an invalid input snapshot");
    batch.emplace<UpsertGeometry>(geom, s.geometries.at(geom));
    expect(untrusted.apply(batch).committed, "one transaction should repair an input snapshot");
    std::cout << "[PASS] incremental validation, rollback and geometry retention\n";
}

} // namespace

int main(int argc, char **argv) {
    const std::string backend = argc > 1 ? argv[1] : "fallback";
    luisa::compute::Context context{argv[0]};
    auto device = context.create_device(backend);

    LuisaPathTracerOptions options;
    options.scheduler = (backend == "fallback" || backend == "simd")
                            ? LuisaPathScheduler::megakernel
                            : LuisaPathScheduler::wavefront_staged;
    options.wavefront_frame_capacity = 4096u;
    options.tuning.dynamic_material_parameters = true;
    // Also exercise mapped shading-instance writes during transform deltas
    // with --ooc and PSYCLES_OOC_LOCAL_INSTANCE_LIMIT_MIB=0.
    if (argc > 2 && std::string{argv[2]} == "--ooc") {
        options.ooc_accel_cache.enabled = true;
        options.ooc_accel_cache.storage_mode = LuisaOocAccelStorageMode::memory;
        options.ooc_accel_cache.gpu_budget_bytes = 128ull << 20u;
        options.ooc_accel_cache.initial_resident_limit = 16u;
    }
    LuisaPathTracerBackend renderer{std::move(device), options};

    const MaterialId panel_mat{1u};
    const MaterialId floor_mat{2u};
    const MaterialId world_mat{3u};
    const GeometryId panel_geom{1u};
    const GeometryId floor_geom{2u};
    const InstanceId panel_inst{1u};
    const InstanceId floor_inst{2u};
    const LightId key_light{1u};
    const CameraId cam_id{1u};

    TriangleMeshDesc panel_mesh{
        .name = "Panel",
        .positions = {{-0.75f, 0.0f, -0.75f},
                      {0.75f, 0.0f, -0.75f},
                      {0.75f, 0.0f, 0.75f},
                      {-0.75f, 0.0f, 0.75f}},
        .triangles = {{0u, 1u, 2u}, {0u, 2u, 3u}},
        .material_slots = {panel_mat}};

    TriangleMeshDesc floor_mesh{
        .name = "Floor",
        .positions = {{-4.0f, -4.0f, -1.0f},
                      {4.0f, -4.0f, -1.0f},
                      {4.0f, 4.0f, -1.0f},
                      {-4.0f, 4.0f, -1.0f}},
        .triangles = {{0u, 1u, 2u}, {0u, 2u, 3u}},
        .material_slots = {floor_mat}};

    LightDesc light_desc{
        .name = "KeyPoint",
        .type = LightType::point,
        .transform = make_translation(0.0f, -2.5f, 1.0f),
        .color = {1.0f, 1.0f, 1.0f},
        .power = 320.0f,
        .size = 0.2f};

    SceneDatabase db;
    {
        SceneDelta d{.base_revision = db.snapshot().revision};
        d.emplace<UpsertMaterial>(
            panel_mat,
            MaterialDesc{.name = "PanelMat",
                         .shader = make_diffuse_shader({0.85f, 0.08f, 0.08f})});
        d.emplace<UpsertMaterial>(
            floor_mat,
            MaterialDesc{.name = "FloorMat",
                         .shader = make_diffuse_shader({0.35f, 0.35f, 0.35f})});
        d.emplace<UpsertMaterial>(
            world_mat,
            MaterialDesc{.name = "WorldMat",
                         .shader = make_world_shader({0.02f, 0.02f, 0.02f})});
        d.emplace<SetWorldShader>(world_mat);
        d.emplace<UpsertGeometry>(panel_geom, panel_mesh);
        d.emplace<UpsertGeometry>(floor_geom, floor_mesh);
        d.emplace<UpsertInstance>(
            panel_inst,
            InstanceDesc{.name = "PanelInst",
                         .geometry = panel_geom,
                         .transform = make_translation(0.0f, 0.0f, 0.0f)});
        d.emplace<UpsertInstance>(
            floor_inst,
            InstanceDesc{.name = "FloorInst",
                         .geometry = floor_geom,
                         .transform = make_translation(0.0f, 0.0f, 0.0f)});
        d.emplace<UpsertLight>(key_light, light_desc);
        d.emplace<UpsertCamera>(cam_id, make_camera(0.0f, -3.2f, 0.0f));
        d.emplace<SetActiveCamera>(cam_id);
        expect(db.apply(d).committed, "initial delta commit failed");
    }

    check_incremental_validation(db);
    auto compiled = renderer.compile_scene(db.snapshot());
    expect(compiled.ok() && compiled.scene != nullptr,
           "initial compile_scene failed");
    expect(compiled.scene->blas_build_count() == 1u, "initial blas != 1");
    expect(compiled.scene->tlas_build_count() == 1u, "initial tlas != 1");

    RenderSettings settings{
        .full_extent = {.width = 32u, .height = 32u},
        .seed = 7u,
        .pixel_filter = PixelFilter::box,
        .filter_width = 1.0f,
        .passes = {PassRequest{
            .kind = PassKind::combined,
            .name = "Combined",
            .channels = 4u}}};
    auto session = renderer.create_session(*compiled.scene, settings);
    expect(session != nullptr, "create_session failed");
    expect(session->executor_build_count() == 1u,
           "initial executor_build_count != 1");

    const auto img_base = render_frame(*session, settings);
    const auto stats_base = compute_stats(img_base);
    expect(stats_base.mean_r > stats_base.mean_b * 1.5,
           "initial panel must read predominantly red");

    // (a) Stale base revision must be rejected safely.
    {
        SceneDelta stale{.base_revision = 999999u};
        stale.emplace<UpsertCamera>(cam_id, make_camera(1.0f, -3.2f, 0.0f));
        const auto res =
            compiled.scene->apply_delta(db.snapshot(), stale, change_bit(SceneChange::cameras));
        expect(!res.updated && !res.diagnostics.empty(),
               "stale base revision should be rejected");
        expect(compiled.scene->blas_build_count() == 1u &&
                   compiled.scene->tlas_build_count() == 1u,
               "stale delta must not rebuild accels");
    }

    // (b) Camera-only delta -> zero BLAS/TLAS/executor rebuilds.
    std::vector<float> img_cam;
    {
        SceneDelta d{.base_revision = db.snapshot().revision};
        d.emplace<UpsertCamera>(cam_id, make_camera(0.8f, -3.2f, 0.2f));
        const auto applied = db.apply(d);
        expect(applied.committed, "camera delta commit failed");
        const auto res = compiled.scene->apply_delta(
            db.snapshot(), d, applied.changes);
        expect(res.updated && !res.blas_rebuilt && !res.tlas_rebuilt,
               "camera delta should not rebuild BLAS or TLAS");
        expect(compiled.scene->blas_build_count() == 1u &&
                   compiled.scene->tlas_build_count() == 1u,
               "camera delta mutated accel counts");
        session->reset(settings);
        expect(session->executor_build_count() == 1u,
               "camera delta must reuse executor");
        img_cam = render_frame(*session, settings);
        expect(mean_abs_diff(img_base, img_cam) > 1.0e-2,
               "camera delta did not change image");
    }

    // (c) Instance transform-only delta -> TLAS PREFER_UPDATE only.
    std::vector<float> img_inst;
    {
        SceneDelta d{.base_revision = db.snapshot().revision};
        d.emplace<UpsertInstance>(
            panel_inst,
            InstanceDesc{.name = "PanelInst",
                         .geometry = panel_geom,
                         .transform = make_translation(1.1f, 0.0f, 0.0f)});
        const auto applied = db.apply(d);
        expect(applied.committed, "instance transform commit failed");
        const auto res = compiled.scene->apply_delta(
            db.snapshot(), d, applied.changes);
        expect(res.updated && !res.blas_rebuilt && res.tlas_rebuilt,
               "instance transform delta must rebuild TLAS only");
        expect(compiled.scene->blas_build_count() == 1u &&
                   compiled.scene->tlas_build_count() == 2u,
               "instance transform delta unexpected accel build counts");
        session->reset(settings);
        expect(session->executor_build_count() == 1u,
               "instance transform delta must reuse executor");
        img_inst = render_frame(*session, settings);
        expect(mean_abs_diff(img_cam, img_inst) > 1.0e-2,
               "instance transform delta did not change image");
    }

    // (d) Analytic light intensity/color delta -> zero BLAS/TLAS/executor rebuilds.
    std::vector<float> img_light;
    {
        LightDesc boosted = light_desc;
        boosted.power = 1200.0f;
        SceneDelta d{.base_revision = db.snapshot().revision};
        d.emplace<UpsertLight>(key_light, boosted);
        const auto applied = db.apply(d);
        expect(applied.committed, "light delta commit failed");
        const auto res = compiled.scene->apply_delta(
            db.snapshot(), d, applied.changes);
        expect(res.updated && res.lights_rebuilt && !res.blas_rebuilt &&
                   !res.tlas_rebuilt,
               "analytic light delta must update in place (updated=" +
                   std::to_string(res.updated) +
                   ", lights=" + std::to_string(res.lights_rebuilt) +
                   ", blas=" + std::to_string(res.blas_rebuilt) +
                   ", tlas=" + std::to_string(res.tlas_rebuilt) + ")");
        expect(compiled.scene->blas_build_count() == 1u &&
                   compiled.scene->tlas_build_count() == 2u,
               "light delta mutated accel build counts");
        session->reset(settings);
        expect(session->executor_build_count() == 1u,
               "analytic light delta must reuse executor");
        img_light = render_frame(*session, settings);
        const auto st_inst = compute_stats(img_inst);
        const auto st_light = compute_stats(img_light);
        expect(st_light.mean_r > st_inst.mean_r * 1.5,
               "boosted light did not increase radiance");
    }

    // (e) Dynamic material parameter color delta -> word buffer update, zero rebuilds.
    {
        // Re-center camera + panel first so color shift is large across pixels.
        {
            SceneDelta d_rec{.base_revision = db.snapshot().revision};
            d_rec.emplace<UpsertCamera>(cam_id, make_camera(0.0f, -3.2f, 0.0f));
            const auto a1 = db.apply(d_rec);
            expect(compiled.scene->apply_delta(db.snapshot(), d_rec, a1.changes).updated,
                   "re-center camera failed");
            SceneDelta d_inst{.base_revision = db.snapshot().revision};
            d_inst.emplace<UpsertInstance>(
                panel_inst,
                InstanceDesc{.name = "PanelInst",
                             .geometry = panel_geom,
                             .transform = make_translation(0.0f, 0.0f, 0.0f)});
            const auto a2 = db.apply(d_inst);
            expect(compiled.scene->apply_delta(db.snapshot(), d_inst, a2.changes).updated,
                   "re-center instance failed");
        }
        SceneDelta d{.base_revision = db.snapshot().revision};
        d.emplace<UpsertMaterial>(
            panel_mat,
            MaterialDesc{.name = "PanelMat",
                         .shader = make_diffuse_shader({0.08f, 0.08f, 0.85f})});
        const auto applied = db.apply(d);
        expect(applied.committed, "material delta commit failed");
        const auto res = compiled.scene->apply_delta(
            db.snapshot(), d, applied.changes);
        expect(res.updated && res.materials_rebuilt && !res.blas_rebuilt &&
                   !res.tlas_rebuilt,
               "dynamic material delta should not rebuild BLAS or TLAS");
        expect(compiled.scene->blas_build_count() == 1u &&
                   compiled.scene->tlas_build_count() == 3u,
               "material delta unexpected accel build counts");
        session->reset(settings);
        expect(session->executor_build_count() == 1u,
               "dynamic material delta must reuse executor");
        const auto img_mat = render_frame(*session, settings);
        const auto st_mat = compute_stats(img_mat);
        expect(st_mat.mean_b > st_mat.mean_r * 1.5,
               "blue material delta did not turn panel blue");
    }

    // (f) Structural geometry delta -> triggers BLAS + TLAS + executor rebuild.
    {
        TriangleMeshDesc larger_panel{
            .name = "LargerPanel",
            .positions = {{-1.4f, 0.0f, -0.9f},
                          {1.4f, 0.0f, -0.9f},
                          {1.4f, 0.0f, 0.9f},
                          {-1.4f, 0.0f, 0.9f},
                          {0.0f, -0.3f, 0.0f}},
            .triangles = {{0u, 1u, 4u},
                          {1u, 2u, 4u},
                          {2u, 3u, 4u},
                          {3u, 0u, 4u}},
            .material_slots = {panel_mat}};
        SceneDelta d{.base_revision = db.snapshot().revision};
        d.emplace<UpsertGeometry>(panel_geom, larger_panel);
        const auto applied = db.apply(d);
        expect(applied.committed, "geometry delta commit failed");
        const auto res = compiled.scene->apply_delta(
            db.snapshot(), d, applied.changes);
        expect(res.updated && res.blas_rebuilt && res.tlas_rebuilt,
               "geometry delta must rebuild BLAS and TLAS");
        expect(compiled.scene->blas_build_count() == 2u &&
                   compiled.scene->tlas_build_count() == 4u,
               "geometry delta build count mismatch");
        session->reset(settings);
        expect(session->executor_build_count() == 2u,
               "geometry structural fallback must increment executor_build_count");
        const auto img_struct = render_frame(*session, settings);
        const auto st_struct = compute_stats(img_struct);
        expect(st_struct.mean_b > 0.05,
               "post-structural render should stay valid and lit");

        // A session created without link tables must handle a change in
        // shadow policy, and restoring it must reproduce the original frame.
        const auto original = db.snapshot().lights.at(key_light);
        for (const bool cast : {false, true}) {
            auto lamp = original;
            lamp.cast_shadow = cast;
            SceneDelta update{.base_revision = db.snapshot().revision};
            update.emplace<UpsertLight>(key_light, lamp);
            const auto change = db.apply(update);
            expect(change.committed, "shadow switch delta commit failed");
            const auto result = compiled.scene->apply_delta(db.snapshot(), update, change.changes);
            expect(result.updated, "shadow switch delta failed");
            const auto builds = session->executor_build_count();
            session->reset(settings);
            expect(session->executor_build_count() > builds,
                   "shadow switch left the previous light link specialization active");
            const auto next = render_frame(*session, settings);
            if (cast) {
                expect(mean_abs_diff(img_struct, next) < 1.e-5,
                       "restoring light visibility did not restore the frame");
            }
        }
    }

    // An existing contribution table must survive light animation. The
    // changed values must actually reach the device, not just skip a rebuild.
    {
        auto lamp = db.snapshot().lights.at(key_light);
        lamp.specular = 0.0f;
        const auto update = [&] {
            SceneDelta d{.base_revision = db.snapshot().revision};
            d.emplace<UpsertLight>(key_light, lamp);
            const auto applied = db.apply(d);
            expect(applied.committed, "contribution delta did not commit");
            const auto result = compiled.scene->apply_delta(db.snapshot(), d, applied.changes);
            expect(result.updated && result.lights_rebuilt, "contribution delta failed");
            session->reset(settings);
            return result;
        };
        update();
        const auto builds = session->executor_build_count();
        const auto blas = compiled.scene->blas_build_count();
        const auto tlas = compiled.scene->tlas_build_count();
        const auto reference = render_frame(*session, settings);
        lamp.diffuse = 0.1f;
        const auto dim = update();
        const auto low = render_frame(*session, settings);
        expect(compute_stats(low).mean_b < 0.5 * compute_stats(reference).mean_b,
               "device kept the previous light contribution");
        lamp.diffuse = 1.0f;
        const auto full = update();
        expect(!dim.blas_rebuilt && !full.blas_rebuilt && !dim.tlas_rebuilt && !full.tlas_rebuilt &&
                   session->executor_build_count() == builds &&
                   compiled.scene->blas_build_count() == blas &&
                   compiled.scene->tlas_build_count() == tlas,
               "stable light contributions rebuilt geometry or the executor");
        expect(mean_abs_diff(reference, render_frame(*session, settings)) < 1.e-5,
               "restoring diffuse light contribution did not restore the frame");
        std::cout << "[PASS] incremental analytic light contributions\n";
    }

    // The second record keeps its position and payload but changes identity.
    // It cannot be treated as an unchanged instance or a transform update.
    {
        auto same_floor = db.snapshot().instances.at(floor_inst);
        SceneDelta replace{.base_revision = db.snapshot().revision};
        replace.emplace<RemoveInstance>(floor_inst);
        replace.emplace<UpsertInstance>(InstanceId{101u}, same_floor);
        const auto applied = db.apply(replace);
        expect(applied.committed, "same-count instance replacement failed");
        const auto result = compiled.scene->apply_delta(
            db.snapshot(), replace, applied.changes);
        expect(result.updated && result.blas_rebuilt && result.tlas_rebuilt,
               "same-count instance replacement reused stale placement IDs");
    }
    // A tangent-space Normal Map can change from a named layer to the
    // default st alias without changing the SVM word count or attribute IDs.
    // The upload has to rebuild the appropriate frame in this case.
    {
        auto geom = db.snapshot().geometries.at(panel_geom);
        geom.uv.values = {{0.f, 0.f}, {1.f, 0.f}, {1.f, 1.f}, {0.f, 1.f}, {.5f, .5f}};
        geom.uv_layers["mirror"].values =
            {{1.f, 0.f}, {0.f, 0.f}, {0.f, 1.f}, {1.f, 1.f}, {.5f, .5f}};
        auto shader = [](const std::string &name) {
            ShaderGraph graph;
            const auto normal = graph.add_node(node_type::normal_map, "Map");
            const auto vector = graph.add_node(node_type::normal_to_vector, "Vector");
            const auto color = graph.add_node(node_type::vector_to_color, "Color");
            const auto emission = graph.add_node(node_type::emission, "Emission");
            expect(graph.set_property(normal, "Attribute", SocketValue::string(name)) &&
                       graph.set_input(normal, "Color", SocketValue::color({.85f, .5f, 1.f})) &&
                       graph.connect({normal, "Normal"}, vector, "Normal") &&
                       graph.connect({vector, "Vector"}, color, "Vector") &&
                       graph.connect({color, "Color"}, emission, "Color"),
                   "normal visibility probe construction failed");
            graph.set_root(ShaderDomain::surface, OutputRef{emission, "Closure"});
            return graph;
        };
        const auto replace = [&](const std::string &name, bool first) {
            SceneDelta change{.base_revision = db.snapshot().revision};
            if (first) { change.emplace<UpsertGeometry>(panel_geom, geom); }
            change.emplace<UpsertMaterial>(
                panel_mat, MaterialDesc{.name = "PanelMat", .shader = shader(name)});
            const auto applied = db.apply(change);
            expect(applied.committed, "normal-map delta failed");
            const auto changed = compiled.scene->apply_delta(db.snapshot(), change, applied.changes);
            expect(changed.updated && changed.blas_rebuilt && changed.tlas_rebuilt,
                   "changing the required UV frame reused stale attributes");
            session->reset(settings);
            return render_frame(*session, settings);
        };
        const auto named = replace("mirror", true);
        const auto primary = replace("st", false);
        expect(mean_abs_diff(named, primary) > 1.e-4,
               "opposite U directions did not change tangent-space shading");
        auto fresh = renderer.compile_scene(db.snapshot());
        expect(fresh.ok() && fresh.scene != nullptr, "fresh normal probe compilation failed");
        auto baseline = renderer.create_session(*fresh.scene, settings);
        expect(baseline != nullptr &&
                   mean_abs_diff(primary, render_frame(*baseline, settings)) < 1.e-5,
               "normal-map shader update disagrees with fresh scene construction");
    }
    std::cout << "test_luisa_scene_delta(" << backend << "): PASS\n";
    return 0;
}
