#include <psycles/capi/psycles_capi.h>

#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <iostream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace {

void expect(bool condition, const std::string &message) {
    if (!condition) {
        std::cerr << "test_psycles_capi FAIL: " << message << std::endl;
        throw std::runtime_error{message};
    }
}

[[nodiscard]] PsyclesCoreCameraDesc make_camera(float x, float y, float z) {
    PsyclesCoreCameraDesc cam{};
    cam.projection = PSYCLES_CORE_PROJECTION_PERSPECTIVE;
    cam.sensor_fit = PSYCLES_CORE_SENSOR_FIT_VERTICAL;
    // Camera facing +Y: +X right, +Z up, local -Z -> +Y.
    const std::array<float, 16u> mat{
        1.0f, 0.0f, 0.0f, 0.0f,
        0.0f, 0.0f, 1.0f, 0.0f,
        0.0f, -1.0f, 0.0f, 0.0f,
        x, y, z, 1.0f};
    for (std::size_t i = 0u; i < 16u; ++i) {
        cam.transform[i] = mat[i];
    }
    cam.field_of_view = 0.78539816f;
    cam.horizontal_field_of_view = 0.78539816f;
    cam.near_clip = 0.05f;
    cam.far_clip = 100.0f;
    cam.aperture_ratio = 1.0f;
    return cam;
}

[[nodiscard]] PsyclesCoreRenderParams make_params(uint32_t w, uint32_t h) {
    PsyclesCoreRenderParams params{};
    params.width = w;
    params.height = h;
    params.seed = 42u;
    params.pixel_filter = PSYCLES_CORE_PIXEL_FILTER_BOX;
    params.filter_width = 1.0f;
    params.spectrum_model = PSYCLES_CORE_SPECTRUM_SRGB;
    params.sampler_model = PSYCLES_CORE_SAMPLER_TABULATED_SOBOL;
    params.caustics_method = PSYCLES_CORE_CAUSTICS_NONE;
    return params;
}

[[nodiscard]] std::array<double, 3u> mean_rgb(const float *rgba,
                                              uint32_t w,
                                              uint32_t h) {
    const std::size_t n = static_cast<std::size_t>(w) * static_cast<std::size_t>(h);
    double r = 0.0, g = 0.0, b = 0.0;
    for (std::size_t i = 0u; i < n; ++i) {
        const float vr = rgba[i * 4u + 0u];
        const float vg = rgba[i * 4u + 1u];
        const float vb = rgba[i * 4u + 2u];
        expect(std::isfinite(vr) && std::isfinite(vg) && std::isfinite(vb),
               "non-finite pixel in C API output");
        r += vr;
        g += vg;
        b += vb;
    }
    return {r / static_cast<double>(n),
            g / static_cast<double>(n),
            b / static_cast<double>(n)};
}

} // namespace

int main(int, char **argv) {
    expect(psycles_core_capi_version() == PSYCLES_CORE_CAPI_VERSION,
           "unexpected psycles_core_capi_version");
    const auto exe_dir = std::filesystem::path{argv[0]}.parent_path();
    char csv[512]{};
    const uint32_t count =
        psycles_core_probe_backends(exe_dir.string().c_str(), csv, sizeof(csv));
    expect(count > 0u && std::string{csv}.find("fallback") != std::string::npos,
           "fallback backend not found in " + exe_dir.string());

    char err[1024]{};
    PsyclesCoreEngineConfig cfg{};
    cfg.scheduler = PSYCLES_CORE_SCHEDULER_MEGAKERNEL;
    cfg.enable_fast_math = 1u;
    cfg.staged_surface_sorting = 1u;
    cfg.staged_direct_light_queue = 1u;
    cfg.dynamic_material_parameters = 1u;

    auto *engine = psycles_core_engine_create(
        exe_dir.string().c_str(), "fallback", &cfg, err, sizeof(err));
    expect(engine != nullptr,
           std::string{"psycles_core_engine_create failed: "} + err);

    auto *builder = psycles_core_scene_builder_create();
    expect(builder != nullptr, "builder create failed");
    const uint64_t red_mat =
        psycles_core_scene_builder_add_diffuse_material(
            builder, "RedBox", 0.85f, 0.08f, 0.08f, 0.2f);
    expect(red_mat != 0u, "add diffuse mat failed");
    const uint64_t world_mat =
        psycles_core_scene_builder_set_background_color(
            builder, 0.05f, 0.05f, 0.05f, 1.0f);
    expect(world_mat != 0u, "set background failed");

    const std::array<float, 12u> quad_pos{
        -0.8f, 0.0f, -0.8f,
         0.8f, 0.0f, -0.8f,
         0.8f, 0.0f,  0.8f,
        -0.8f, 0.0f,  0.8f};
    const std::array<uint32_t, 6u> quad_tris{0u, 1u, 2u, 0u, 2u, 3u};
    PsyclesCoreMeshDesc quad_desc{};
    quad_desc.name = "Panel";
    quad_desc.positions_xyz = quad_pos.data();
    quad_desc.vertex_count = 4u;
    quad_desc.triangles_u32 = quad_tris.data();
    quad_desc.triangle_count = 2u;
    quad_desc.material_ids = &red_mat;
    quad_desc.material_slot_count = 1u;
    const uint64_t geom = psycles_core_scene_builder_add_mesh(builder, &quad_desc);
    expect(geom != 0u, "add mesh failed");

    const std::array<float, 16u> id_tfm{
        1.0f, 0.0f, 0.0f, 0.0f,
        0.0f, 1.0f, 0.0f, 0.0f,
        0.0f, 0.0f, 1.0f, 0.0f,
        0.0f, 0.0f, 0.0f, 1.0f};
    const uint64_t inst = psycles_core_scene_builder_add_instance(
        builder, "PanelInst", geom, id_tfm.data());
    expect(inst != 0u, "add instance failed");
    const uint64_t light = psycles_core_scene_builder_add_point_light(
        builder, "Key", 0.0f, -2.5f, 0.5f, 1.0f, 1.0f, 1.0f, 250.0f, 0.25f);
    expect(light != 0u, "add light failed");
    const auto cam0 = make_camera(0.0f, -3.0f, 0.0f);
    const uint64_t cam_id =
        psycles_core_scene_builder_set_camera(builder, &cam0);
    expect(cam_id != 0u, "set camera failed");

    auto *scene = psycles_core_scene_compile(engine, builder, err, sizeof(err));
    psycles_core_scene_builder_destroy(builder);
    expect(scene != nullptr, std::string{"scene compile failed: "} + err);
    expect(psycles_core_scene_blas_build_count(scene) == 1u,
           "initial BLAS build count != 1");
    expect(psycles_core_scene_tlas_build_count(scene) == 1u,
           "initial TLAS build count != 1");

    const auto params = make_params(32u, 32u);
    auto *session =
        psycles_core_session_create(engine, scene, &params, err, sizeof(err));
    expect(session != nullptr, std::string{"session create failed: "} + err);
    expect(psycles_core_session_executor_build_count(session) == 1u,
           "initial executor build count != 1");

    expect(psycles_core_session_render_samples(
               session, 0u, 4u, 4u, 1u, err, sizeof(err)) == 1,
           std::string{"render_samples failed: "} + err);
    const float *ptr = nullptr;
    uint32_t rw = 0u, rh = 0u;
    expect(psycles_core_session_get_combined_rgba(session, &ptr, &rw, &rh) == 1,
           "get_combined_rgba failed");
    expect(rw == 32u && rh == 32u && ptr != nullptr, "unexpected extent");
    const auto rgb0 = mean_rgb(ptr, rw, rh);
    expect(rgb0[0u] > rgb0[2u] * 2.0 && rgb0[0u] > 0.05,
           "initial render should show bright red panel");

    // Incremental transform update should bump TLAS only and reuse executor.
    PsyclesCoreSceneUpdateStats stats{};
    std::array<float, 16u> shifted_tfm = id_tfm;
    shifted_tfm[12u] = 2.5f;
    expect(psycles_core_scene_set_instance_transform(
               scene, inst, shifted_tfm.data(), &stats, err, sizeof(err)) == 1,
           std::string{"set_instance_transform failed: "} + err);
    expect(stats.tlas_rebuilt == 1u && stats.blas_rebuilt == 0u,
           "instance transform should rebuild TLAS only");
    expect(stats.blas_build_count == 1u && stats.tlas_build_count == 2u,
           "unexpected build counts after transform update");

    // Dynamic material color swap -> blue, move panel back to center.
    expect(psycles_core_scene_set_instance_transform(
               scene, inst, id_tfm.data(), &stats, err, sizeof(err)) == 1,
           "restore transform failed");
    expect(psycles_core_scene_set_diffuse_material_color(
               scene, red_mat, 0.08f, 0.08f, 0.85f, &stats, err, sizeof(err)) == 1,
           std::string{"set_diffuse_material_color failed: "} + err);
    expect(stats.materials_rebuilt == 1u && stats.blas_build_count == 1u,
           "material color swap should reuse BLAS");

    expect(psycles_core_session_reset(session, &params, err, sizeof(err)) == 1,
           std::string{"session reset failed: "} + err);
    expect(psycles_core_session_render_samples(
               session, 0u, 4u, 4u, 1u, err, sizeof(err)) == 1,
           "second render failed");
    expect(psycles_core_session_get_combined_rgba(session, &ptr, &rw, &rh) == 1,
           "get_combined_rgba after reset failed");
    const auto rgb1 = mean_rgb(ptr, rw, rh);
    expect(rgb1[2u] > rgb1[0u] * 2.0,
           "panel should now render blue after dynamic material update");
    expect(psycles_core_session_executor_build_count(session) == 1u,
           "executor should have been reused across camera/transform/material deltas");

    // Async viewport progressive render + camera request.
    auto *vp =
        psycles_core_viewport_start(session, 4u, 1u, 1u, err, sizeof(err));
    expect(vp != nullptr, std::string{"viewport start failed: "} + err);
    const auto cam1 = make_camera(0.4f, -3.2f, 0.0f);
    expect(psycles_core_viewport_request_camera(vp, &cam1, &params, 4u, 1u) >= 0,
           "viewport request_camera failed");
    psycles_core_viewport_wait(vp);
    PsyclesCoreViewportStatus st{};
    expect(psycles_core_viewport_poll(vp, &st, err, sizeof(err)) == 1,
           "viewport poll failed");
    expect(st.is_finished == 1u &&
               st.state == PSYCLES_CORE_VIEWPORT_STATE_DONE &&
               st.rendered_samples == 4u &&
               st.frame_generation >= 1u,
           "viewport task did not complete cleanly (finished=" +
               std::to_string(st.is_finished) +
               ", state=" + std::to_string(st.state) +
               ", rendered=" + std::to_string(st.rendered_samples) +
               ", gen=" + std::to_string(st.frame_generation) +
               ", err=" + err + ")");
    std::vector<float> frame(32u * 32u * 4u, 0.0f);
    uint32_t fw = 0u, fh = 0u;
    uint64_t gen = 0u;
    expect(psycles_core_viewport_copy_frame(
               vp, frame.data(), frame.size(), &fw, &fh, &gen) == 1,
           "viewport copy_frame failed");
    expect(fw == 32u && fh == 32u && gen >= 1u, "viewport frame extent invalid");

    psycles_core_viewport_destroy(vp);
    psycles_core_session_destroy(session);
    psycles_core_scene_destroy(scene);
    psycles_core_engine_destroy(engine);
    psycles_core_shutdown_runtime();
    std::cout << "test_psycles_capi: PASS\n";
    return 0;
}
