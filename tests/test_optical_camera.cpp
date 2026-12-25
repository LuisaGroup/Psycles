// SPDX-License-Identifier: Apache-2.0
#include "cornell_scene.h"
#include "independent_samples.h"
#include "../src/render/sensors/program.h"

#include <psycles/io/image.h>
#include <psycles/io/optical_prescription.h>
#include <psycles/platform/device_execution.h>
#include <psycles/render/integrators/integrator.h>
#include <psycles/render/lenses/compile.h>
#include <psycles/render/lenses/fit.h>
#include <psycles/render/schedule/renderer.h>

#include <luisa/luisa-compute.h>

#include <cmath>
#include <filesystem>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
namespace scene = psycles::scene;
namespace render = psycles::render;
namespace optics = render::lenses::optics;
using render::detail::bind_camera;
const std::filesystem::path fixtures{PSYCLES_OPTICAL_FIXTURES};

void require(bool ok, const char *label) {
    if (!ok) { throw std::runtime_error(label); }
}

void set_lens(scene::CameraDesc &cam, const optics::Prescription &p) {
    const auto lens = std::make_shared<const scene::CompoundLens>(optics::compile(p));
    require(lens->valid(), "invalid optical calibration");
    cam.model.kind = scene::CameraModelKind::compound_lens;
    cam.model.compound_lens = lens;
    cam.focal_distance = float(.001 * p.focus);
    cam.aperture_radius = lens->aperture_extent();
}

void check_integrator_bindings() {
    auto &registry = render::IntegratorRegistry::instance();
    auto projective = [&](const scene::IntegratorConfig &config) {
        const auto instance = registry.create(config);
        require(instance != nullptr, "missing built-in integrator");
        return instance->capabilities().requires_projective_sensor;
    };
    // PT and SPPM both use the registered camera path. Only an active
    // surface cache adds a second projection requirement to ordinary PT.
    scene::IntegratorConfig path{.plugin_name = "path"};
    require(!projective(path), "ordinary PT lost the optical camera");
    require(!projective({.plugin_name = "sppm"}), "SPPM lost the optical camera");
    require(projective({.plugin_name = "gdpt"}), "GDPT lost its projective sensor requirement");
    path.use_nrc = true;
    require(projective(path), "cached PT accepted a non-projective sensor");
    path.nrc_mode = 2; // path_only
    require(!projective(path), "disabled cache still changed the camera requirements");
}

void check_layout(scene::CameraDesc cam) {
    auto p = psycles::io::read_prescription(fixtures / "modes.lensx", 36, 2, 16);
    set_lens(cam, p);
    const auto first = bind_camera(cam, false);
    require(first.optics.geometric_dispersion && !first.optics.spectral_transmission,
            "chromatic OPD must select one geometric wavelength");
    p.aberrations[0].opd[0] += 19.;
    set_lens(cam, p);
    require(first == bind_camera(cam, false), "coefficient-only edit recompiled the lens");
    p.aberrations[0].mode.n = 6;
    set_lens(cam, p);
    require(first != bind_camera(cam, false), "new polynomial reused an old recording");
    require(first.optics.binding && !first.optics.ideal_projection,
            "registered lens was replaced by a perspective projection");
    // Moving a raster between crops cannot change which interpolation
    // stencil is recorded. Only crossing the pitch threshold can do so.
    require(!optics::fitted::share_fit_fields(191.) && optics::fitted::share_fit_fields(192.),
            "unsafe finite-difference stencil");
}

double mean_green(scene::RenderSession &session) {
    psycles::io::MemoryOutputSink sink;
    constexpr unsigned count = 19;
    require(session.render_samples({.first = 0, .count = count, .offset = 0, .total = count}, sink),
            "render failed");
    const auto *color = sink.find(scene::PassKind::combined);
    const auto *samples = sink.find(scene::PassKind::sample_count);
    require(color && samples && color->pixels.size() == 4u * 11u * 9u &&
            samples->pixels.size() == 11u * 9u, "unexpected film extent");
    double green = 0;
    for (unsigned i = 0; i < samples->pixels.size(); ++i) {
        require(samples->pixels[i] == count, "lost a blocked or recycled camera sample");
        for (unsigned c = 0; c < 4; ++c) {
            require(std::isfinite(color->pixels[4 * i + c]), "non-finite pixel");
        }
        green += color->pixels[4 * i + 1];
    }
    return green / double(samples->pixels.size());
}

void check_session(luisa::compute::Device &device) {
    auto source = psycles::test_support::cornell::make_cornell_box(false, false);
    auto &cam = source.cameras.at(*source.active_camera);
    check_integrator_bindings();
    check_layout(cam);
    // Keep a real acceleration structure, but place all geometry beyond the
    // far clip. Equal-energy illumination isolates the lens response.
    cam.transform.elements[14] = 50.f;
    cam.far_clip = 5.f;
    source.materials.at(*source.world_shader).shader =
        psycles::test_support::cornell::background_graph({1.f, 1.f, 1.f}, 1.f);
    source.world_sample_map_resolution = 16u;
    auto slab = psycles::io::read_prescription(fixtures / "slab.lensx", 36, 2, 1.e9);
    slab.media[1].attenuation = {{360, .01}, {830, .01}};
    set_lens(cam, slab);
    const auto layout = bind_camera(cam, false);
    require(layout.optics.spectral_transmission && !layout.optics.geometric_dispersion,
            "absorbing achromatic slab lost its spectral packet");

    render::EngineConfig options;
    options.scheduler = psycles::platform::execution_policy(device).is_cpu()
                            ? render::PathScheduler::megakernel : render::PathScheduler::wavefront_staged;
    options.wavefront_frame_capacity = 64u;
    render::Engine engine{luisa::compute::Device{device.impl_shared()}, options};
    auto compiled = engine.compile_scene(source);
    require(compiled.ok() && compiled.scene, "failed to compile the lens test scene");
    scene::RenderSettings settings{.full_extent = {11u, 9u}, .seed = 323u,
                                   .pixel_filter = scene::PixelFilter::box, .filter_width = 1.f};
    settings.integrator.spectrum.plugin_name = "hero_4";
    settings.integrator.caustics_solver.clear();
    settings.passes = {{.kind = scene::PassKind::combined, .channels = 4u},
                       {.kind = scene::PassKind::sample_count, .channels = 1u}};
    require(psycles::test_support::check_independent_samples(engine, *compiled.scene, settings),
            "camera paths depend on batch boundaries or crop origin");
    auto session = engine.create_session(*compiled.scene, settings);
    require(bool(session), "no optical session");
    const double light = mean_green(*session);
    auto changed = cam;
    slab.media[1].attenuation = {{360, .35}, {830, .35}};
    set_lens(changed, slab);
    require(layout == bind_camera(changed, false), "absorption change broke structural equality");
    require(session->update_camera(changed, settings), "material edit rejected");
    const double dark = mean_green(*session);
    const auto absorbing_camera = changed;
    // Every path crosses at least 2 mm, some cross more after reflection.
    require(light > 0 && dark > 0 && dark < .53 * light, "new calibration data did not reach the shader");
    require(session->executor_build_count() == 1, "changing only absorption rebuilt the executor");
    require(session->update_camera(cam, settings), "restore calibration");
    const double restored = mean_green(*session);
    require(std::abs(restored - light) <= 2.e-6 * light, "stale calibration after restore");
    require(session->executor_build_count() == 1, "restored lens rebuilt the executor");
    auto chromatic = psycles::io::read_prescription(fixtures / "modes.lensx", 36, 2, 16);
    set_lens(changed, chromatic);
    require(session->update_camera(changed, settings), "change to dispersive lens");
    const double waves = mean_green(*session);
    require(session->executor_build_count() == 2 && waves > 0, "new lens failed to rebuild");
    std::cout << "green=" << light << " absorbing=" << dark << " restored=" << restored
              << " OPD=" << waves << " executor builds=" << session->executor_build_count() << '\n';

    // Repeat through the public incremental scene API. This switches from
    // a short wavefront table to a longer calibrated train, then updates
    // only its spectral samples. The acceleration structures must survive.
    scene::SceneDatabase db{source};
    const auto change = [&](const scene::CameraDesc &next) {
        scene::SceneDelta edit{.base_revision = db.snapshot().revision};
        edit.emplace<scene::UpsertCamera>(*source.active_camera, next);
        const auto applied = db.apply(edit);
        require(applied.committed, "camera transaction rejected");
        const auto synced = compiled.scene->apply_delta(db.snapshot(), edit, applied.changes);
        require(synced.updated && !synced.blas_rebuilt && !synced.tlas_rebuilt,
                "camera transaction rebuilt scene geometry");
        session->reset(settings);
        return mean_green(*session);
    };
    require(std::abs(change(absorbing_camera) - dark) <= 2.e-6 * dark, "delta lost absorption");
    const auto built = session->executor_build_count();
    require(std::abs(change(cam) - light) <= 2.e-6 * light, "delta did not restore the original lens");
    require(session->executor_build_count() == built, "delta rebuilt a matching lens program");
    auto broken = cam;
    auto truncated = std::make_shared<scene::optics::Program>(*cam.model.compound_lens->program);
    truncated->words.pop_back();
    auto invalid = std::make_shared<scene::CompoundLens>(*cam.model.compound_lens);
    invalid->program = truncated;
    broken.model.compound_lens = invalid;
    const auto prior = db.snapshot().revision;
    scene::SceneDelta edit{.base_revision = prior};
    edit.emplace<scene::UpsertCamera>(*source.active_camera, broken);
    require(!db.apply(edit).committed && db.snapshot().revision == prior,
            "truncated optical table entered the scene database");

    auto unsupported = settings;
    unsupported.integrator.integrator_config.plugin_name = "bdpt";
    try {
        (void)engine.create_session(*compiled.scene, unsupported);
    } catch (const std::invalid_argument &e) {
        require(std::string{e.what()}.find("projective sensor") != std::string::npos,
                "missing projective diagnostic");
        return;
    }
    throw std::runtime_error("the projective runner silently replaced the optical lens");
}
} // namespace

int main(int argc, char **argv) {
    try {
        luisa::compute::Context context{argv[0]};
        auto device = context.create_device(argc > 1 ? argv[1] : "fallback");
        check_session(device);
        return 0;
    } catch (const std::exception &e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
