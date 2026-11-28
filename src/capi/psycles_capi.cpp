#include "psycles_capi_internal.h"

#include <psycles/compiler/core_nodes.h>
#include <psycles/compiler/direct_material_builder.h>
#include <psycles/core/parallel.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <exception>
#include <sstream>

namespace psycles::capi::detail {

void write_cstr(char *dst, std::size_t cap, std::string_view text) noexcept {
    if (dst == nullptr || cap == 0u) {
        return;
    }
    const auto n = std::min(text.size(), cap - 1u);
    if (n > 0u) {
        std::memcpy(dst, text.data(), n);
    }
    dst[n] = '\0';
}

void CoreOutputSink::begin(const psycles::contract::RenderSettings &settings) {
    _cancelled = false;
    _window = settings.window.width > 0u && settings.window.height > 0u
                  ? settings.window
                  : psycles::contract::PixelWindow{
                        .x = 0u,
                        .y = 0u,
                        .width = std::max(settings.full_extent.width, 1u),
                        .height = std::max(settings.full_extent.height, 1u)};
    _width = _window.width;
    _height = _window.height;
    _rgba.assign(
        static_cast<std::size_t>(_width) *
            static_cast<std::size_t>(_height) * 4u,
        0.0f);
}

void CoreOutputSink::write(const psycles::contract::PassTile &tile) {
    if (tile.pass.kind != psycles::contract::PassKind::combined ||
        tile.pass.channels != 4u) {
        return;
    }
    const auto expected =
        static_cast<std::size_t>(tile.window.width) *
        static_cast<std::size_t>(tile.window.height) * 4u;
    if (tile.pixels.size() != expected) {
        return;
    }
    if (tile.window.x < _window.x || tile.window.y < _window.y ||
        tile.window.x + tile.window.width > _window.x + _window.width ||
        tile.window.y + tile.window.height > _window.y + _window.height) {
        return;
    }
    const auto local_x0 = tile.window.x - _window.x;
    const auto local_y0 = tile.window.y - _window.y;
    const auto row_floats =
        static_cast<std::size_t>(tile.window.width) * 4u;
    for (std::uint32_t y = 0u; y < tile.window.height; ++y) {
        const auto src_off = static_cast<std::size_t>(y) * row_floats;
        const auto logical_y = local_y0 + y;
        const auto dst_y = _flip_y ? (_height - 1u - logical_y) : logical_y;
        const auto dst_off =
            (static_cast<std::size_t>(dst_y) * _width + local_x0) * 4u;
        std::copy_n(
            tile.pixels.begin() + static_cast<std::ptrdiff_t>(src_off),
            row_floats,
            _rgba.begin() + static_cast<std::ptrdiff_t>(dst_off));
    }
}

psycles::contract::CameraDesc convert_camera(const PsyclesCoreCameraDesc &src) {
    psycles::contract::CameraDesc dst;
    switch (src.projection) {
        case PSYCLES_CORE_PROJECTION_ORTHOGRAPHIC:
            dst.projection = psycles::contract::CameraProjection::orthographic;
            break;
        case PSYCLES_CORE_PROJECTION_PANORAMA:
            dst.projection = psycles::contract::CameraProjection::panorama;
            break;
        case PSYCLES_CORE_PROJECTION_PERSPECTIVE:
        default:
            dst.projection = psycles::contract::CameraProjection::perspective;
            break;
    }
    switch (src.sensor_fit) {
        case PSYCLES_CORE_SENSOR_FIT_HORIZONTAL:
            dst.sensor_fit = psycles::contract::CameraSensorFit::horizontal;
            break;
        case PSYCLES_CORE_SENSOR_FIT_VERTICAL:
            dst.sensor_fit = psycles::contract::CameraSensorFit::vertical;
            break;
        case PSYCLES_CORE_SENSOR_FIT_AUTO:
        default:
            dst.sensor_fit = psycles::contract::CameraSensorFit::automatic;
            break;
    }
    for (std::size_t i = 0u; i < 16u; ++i) {
        dst.transform.elements[i] = src.transform[i];
    }
    dst.field_of_view =
        src.field_of_view > 0.0f ? src.field_of_view : 0.78539816339f;
    dst.horizontal_field_of_view = src.horizontal_field_of_view > 0.0f
                                       ? src.horizontal_field_of_view
                                       : dst.field_of_view;
    dst.orthographic_scale =
        src.orthographic_scale > 0.0f ? src.orthographic_scale : 1.0f;
    dst.lens_shift_x = src.lens_shift_x;
    dst.lens_shift_y = src.lens_shift_y;
    dst.near_clip = std::max(src.near_clip, 1.0e-5f);
    dst.far_clip = std::max(src.far_clip, dst.near_clip + 1.0e-2f);
    dst.aperture_radius = std::max(src.aperture_radius, 0.0f);
    dst.focal_distance = std::max(src.focal_distance, 0.0f);
    dst.aperture_blades = src.aperture_blades;
    dst.aperture_rotation = src.aperture_rotation;
    dst.aperture_ratio =
        src.aperture_ratio > 0.0f ? src.aperture_ratio : 1.0f;
    return dst;
}

psycles::contract::RenderSettings make_render_settings(
    const PsyclesCoreRenderParams *params) {
    using namespace psycles::contract;
    RenderSettings settings;
    const auto width =
        params != nullptr && params->width > 0u ? params->width : 256u;
    const auto height =
        params != nullptr && params->height > 0u ? params->height : 256u;
    settings.full_extent = {.width = width, .height = height};
    if (params != nullptr && params->window_width > 0u &&
        params->window_height > 0u) {
        const auto wx = std::min(params->window_x, width - 1u);
        const auto wy = std::min(params->window_y, height - 1u);
        settings.window = {
            .x = wx,
            .y = wy,
            .width = std::min(params->window_width, width - wx),
            .height = std::min(params->window_height, height - wy)};
    }
    if (params != nullptr) {
        settings.seed = params->seed;
        settings.transparent_background =
            params->transparent_background != 0u;
        switch (params->pixel_filter) {
            case PSYCLES_CORE_PIXEL_FILTER_BOX:
                settings.pixel_filter = PixelFilter::box;
                break;
            case PSYCLES_CORE_PIXEL_FILTER_GAUSSIAN:
                settings.pixel_filter = PixelFilter::gaussian;
                break;
            case PSYCLES_CORE_PIXEL_FILTER_BLACKMAN_HARRIS:
            default:
                settings.pixel_filter = PixelFilter::blackman_harris;
                break;
        }
        settings.filter_width =
            params->filter_width > 0.0f ? params->filter_width : 1.5f;
        switch (params->spectrum_model) {
            case PSYCLES_CORE_SPECTRUM_XYZ3:
                settings.integrator.spectrum = {.kind = SpectrumKind::xyz3};
                settings.integrator.spectral_rendering = true;
                settings.integrator.spectral_mode = SpectralMode::xyz3;
                break;
            case PSYCLES_CORE_SPECTRUM_HERO_4:
                settings.integrator.spectrum = {.kind = SpectrumKind::hero_4};
                settings.integrator.spectral_rendering = true;
                settings.integrator.spectral_mode = SpectralMode::hero4;
                break;
            case PSYCLES_CORE_SPECTRUM_HERO_8:
                settings.integrator.spectrum = {.kind = SpectrumKind::hero_8};
                settings.integrator.spectral_rendering = true;
                settings.integrator.spectral_mode = SpectralMode::hero4;
                break;
            case PSYCLES_CORE_SPECTRUM_ONE:
                settings.integrator.spectrum = {
                    .kind = SpectrumKind::one_wavelength};
                settings.integrator.spectral_rendering = true;
                settings.integrator.spectral_mode = SpectralMode::hero4;
                break;
            case PSYCLES_CORE_SPECTRUM_SRGB:
            default:
                settings.integrator.spectrum = {.kind = SpectrumKind::srgb};
                settings.integrator.spectral_rendering = false;
                settings.integrator.spectral_mode = SpectralMode::none;
                break;
        }
        switch (params->sampler_model) {
            case PSYCLES_CORE_SAMPLER_SOBOL_BURLEY:
                settings.integrator.sampler = {
                    .kind = SamplerKind::sobol_burley};
                break;
            case PSYCLES_CORE_SAMPLER_PMJ02BN:
                settings.integrator.sampler = {.kind = SamplerKind::pmj02bn};
                break;
            case PSYCLES_CORE_SAMPLER_INDEPENDENT:
                settings.integrator.sampler = {
                    .kind = SamplerKind::independent};
                break;
            case PSYCLES_CORE_SAMPLER_TABULATED_SOBOL:
            default:
                settings.integrator.sampler = {
                    .kind = SamplerKind::tabulated_sobol};
                break;
        }
        switch (params->caustics_method) {
            case PSYCLES_CORE_CAUSTICS_MNEE:
                settings.integrator.caustics_method = CausticsMethod::mnee;
                break;
            case PSYCLES_CORE_CAUSTICS_SMS:
                settings.integrator.caustics_method = CausticsMethod::sms;
                break;
            case PSYCLES_CORE_CAUSTICS_NONE:
            default:
                settings.integrator.caustics_method = CausticsMethod::none;
                break;
        }
        settings.integrator.sms_unbiased = params->sms_unbiased != 0u;
        if (params->sms_max_trials > 0u) {
            settings.integrator.sms_max_trials = params->sms_max_trials;
        }
    }
    settings.passes = {PassRequest{
        .kind = PassKind::combined,
        .name = "Combined",
        .light_group = {},
        .channels = 4u}};
    return settings;
}

namespace {

[[nodiscard]] psycles::luisa_backend::LuisaPathScheduler resolve_scheduler(
    std::uint32_t value,
    std::string_view backend) noexcept {
    using psycles::luisa_backend::LuisaPathScheduler;
    switch (value) {
        case PSYCLES_CORE_SCHEDULER_MEGAKERNEL:
            return LuisaPathScheduler::megakernel;
        case PSYCLES_CORE_SCHEDULER_MEGAKERNEL_PER_SAMPLE:
            return LuisaPathScheduler::megakernel_per_sample;
        case PSYCLES_CORE_SCHEDULER_WAVEFRONT:
            return LuisaPathScheduler::wavefront;
        case PSYCLES_CORE_SCHEDULER_WAVEFRONT_GRAPH:
            return LuisaPathScheduler::wavefront_graph;
        case PSYCLES_CORE_SCHEDULER_WAVEFRONT_STAGED:
            return LuisaPathScheduler::wavefront_staged;
        case PSYCLES_CORE_SCHEDULER_PERSISTENT:
            return LuisaPathScheduler::persistent;
        case PSYCLES_CORE_SCHEDULER_AUTO:
        default:
            return (backend == "fallback" || backend == "simd")
                       ? LuisaPathScheduler::megakernel
                       : LuisaPathScheduler::wavefront_staged;
    }
}

void write_update_stats(
    PsyclesCoreSceneUpdateStats *out_stats,
    const psycles::contract::SceneUpdateResult &res,
    const psycles::contract::CompiledScene &compiled) noexcept {
    if (out_stats == nullptr) {
        return;
    }
    *out_stats = PsyclesCoreSceneUpdateStats{
        .updated = static_cast<uint8_t>(res.updated ? 1u : 0u),
        .requires_session_reset =
            static_cast<uint8_t>(res.requires_session_reset ? 1u : 0u),
        .blas_rebuilt = static_cast<uint8_t>(res.blas_rebuilt ? 1u : 0u),
        .tlas_rebuilt = static_cast<uint8_t>(res.tlas_rebuilt ? 1u : 0u),
        .lights_rebuilt = static_cast<uint8_t>(res.lights_rebuilt ? 1u : 0u),
        .materials_rebuilt =
            static_cast<uint8_t>(res.materials_rebuilt ? 1u : 0u),
        .blas_build_count = compiled.blas_build_count(),
        .tlas_build_count = compiled.tlas_build_count(),
        .new_revision = res.new_revision};
}

[[nodiscard]] int commit_and_apply_delta(
    CoreSceneImpl &scene,
    psycles::contract::SceneDelta delta,
    PsyclesCoreSceneUpdateStats *out_stats,
    char *err_buf,
    std::size_t err_cap) {
    const auto applied = scene.database.apply(delta);
    if (!applied.committed) {
        std::ostringstream oss;
        for (const auto &d : applied.diagnostics) {
            if (oss.tellp() > 0) oss << "; ";
            oss << d.message;
        }
        write_cstr(
            err_buf, err_cap,
            oss.str().empty() ? "scene delta apply failed" : oss.str());
        return -1;
    }
    const auto updated = scene.compiled->apply_delta(
        scene.database.snapshot(), delta, applied.changes);
    write_update_stats(out_stats, updated, *scene.compiled);
    if (!updated.updated && !updated.diagnostics.empty()) {
        write_cstr(err_buf, err_cap, updated.diagnostics.front().message);
        return -1;
    }
    return 1;
}

}// namespace

}// namespace psycles::capi::detail

using namespace psycles::capi::detail;

extern "C" {

uint32_t psycles_core_capi_version(void) { return PSYCLES_CORE_CAPI_VERSION; }

uint32_t psycles_core_probe_backends(
    const char *runtime_dir,
    char *out_csv,
    size_t out_cap) {
    if (runtime_dir == nullptr || *runtime_dir == '\0') {
        write_cstr(out_csv, out_cap, "");
        return 0u;
    }
    try {
        const auto dir = utf8_path(runtime_dir);
        if (!std::filesystem::is_directory(dir)) {
            write_cstr(out_csv, out_cap, "");
            return 0u;
        }
#if defined(_WIN32)
        constexpr std::string_view prefix = "luisa-backend-";
        constexpr std::array<std::string_view, 1> exts{".dll"};
        constexpr std::array<std::string_view, 7> priority{
            "vk", "dx", "hip", "metal", "metal4", "fallback", "simd"};
#elif defined(__APPLE__)
        constexpr std::string_view prefix = "libluisa-backend-";
        constexpr std::array<std::string_view, 2> exts{".so", ".dylib"};
        constexpr std::array<std::string_view, 7> priority{
            "metal", "metal4", "vk", "dx", "hip", "fallback", "simd"};
#else
        constexpr std::string_view prefix = "libluisa-backend-";
        constexpr std::array<std::string_view, 1> exts{".so"};
        constexpr std::array<std::string_view, 7> priority{
            "vk", "hip", "dx", "metal", "metal4", "fallback", "simd"};
#endif
        std::string csv;
        uint32_t count = 0u;
        for (const auto name : priority) {
            bool found = false;
            for (const auto ext : exts) {
                const auto filename =
                    std::string{prefix} + std::string{name} + std::string{ext};
                std::error_code ec;
                if (std::filesystem::is_regular_file(dir / filename, ec)) {
                    found = true;
                    break;
                }
            }
            if (found) {
                if (!csv.empty()) csv.push_back(',');
                csv.append(name);
                ++count;
            }
        }
        write_cstr(out_csv, out_cap, csv);
        return count;
    } catch (...) {
        write_cstr(out_csv, out_cap, "");
        return 0u;
    }
}

PsyclesCoreEngine *psycles_core_engine_create(
    const char *runtime_dir,
    const char *backend_name,
    const PsyclesCoreEngineConfig *cfg,
    char *err_buf,
    size_t err_cap) {
    write_cstr(err_buf, err_cap, "");
    try {
        if (runtime_dir == nullptr || *runtime_dir == '\0' ||
            backend_name == nullptr || *backend_name == '\0') {
            write_cstr(err_buf, err_cap,
                       "runtime_dir and backend_name must not be empty");
            return nullptr;
        }
        const auto rt_path = utf8_path(runtime_dir);
        if (!std::filesystem::exists(rt_path)) {
            write_cstr(err_buf, err_cap, "runtime_dir does not exist");
            return nullptr;
        }
        std::filesystem::path data_path = rt_path;
        if (cfg != nullptr && cfg->cache_dir != nullptr &&
            *cfg->cache_dir != '\0') {
            data_path = utf8_path(cfg->cache_dir);
            std::filesystem::create_directories(data_path);
        }
        auto engine = std::make_shared<CoreEngineImpl>();
        engine->backend_name = backend_name;
        engine->context = std::make_unique<luisa::compute::Context>(
            rt_path.string(), data_path.string());
        auto device = engine->context->create_device(engine->backend_name);

        psycles::luisa_backend::LuisaPathTracerOptions options;
        options.next_event_estimation = true;
        options.scheduler = resolve_scheduler(
            cfg != nullptr ? cfg->scheduler : PSYCLES_CORE_SCHEDULER_AUTO,
            engine->backend_name);
        if (cfg != nullptr) {
            options.enable_fast_math = cfg->enable_fast_math != 0u;
            options.staged_surface_sorting =
                cfg->staged_surface_sorting != 0u;
            options.staged_direct_light_queue =
                cfg->staged_direct_light_queue != 0u;
            options.tuning.dynamic_material_parameters =
                cfg->dynamic_material_parameters != 0u;
            if (cfg->wavefront_frame_capacity > 0u) {
                options.wavefront_frame_capacity =
                    cfg->wavefront_frame_capacity;
            }
            if (cfg->wavefront_execution_block_size > 0u &&
                psycles::luisa_backend::
                    valid_luisa_wavefront_execution_block_size(
                        cfg->wavefront_execution_block_size)) {
                options.wavefront_execution_block_size =
                    cfg->wavefront_execution_block_size;
            }
        }
        engine->renderer =
            std::make_unique<psycles::luisa_backend::LuisaPathTracerBackend>(
                std::move(device), options);
        return new PsyclesCoreEngine{.impl = std::move(engine)};
    } catch (const std::exception &e) {
        write_cstr(err_buf, err_cap, e.what());
        return nullptr;
    } catch (...) {
        write_cstr(err_buf, err_cap, "unknown error creating core engine");
        return nullptr;
    }
}

void psycles_core_engine_destroy(PsyclesCoreEngine *engine) {
    delete engine;
}

PsyclesCoreSceneBuilder *psycles_core_scene_builder_create(void) {
    return new PsyclesCoreSceneBuilder{};
}

void psycles_core_scene_builder_destroy(PsyclesCoreSceneBuilder *builder) {
    delete builder;
}

uint64_t psycles_core_scene_builder_add_diffuse_material(
    PsyclesCoreSceneBuilder *builder,
    const char *name,
    float r,
    float g,
    float b,
    float roughness) {
    if (builder == nullptr) return 0u;
    using namespace psycles::contract;
    using namespace psycles::compiler;
    const auto id_val = builder->next_id++;
    ShaderGraph graph;
    const auto diff = graph.add_node(node_type::diffuse_bsdf, "Diffuse");
    (void)graph.set_input(diff, "Color", SocketValue::color({r, g, b}));
    (void)graph.set_input(diff, "Roughness", SocketValue::floating(roughness));
    graph.set_root(ShaderDomain::surface,
                   OutputRef{.node = diff, .socket = "Closure"});

    SceneDelta delta{.base_revision = builder->database.snapshot().revision};
    delta.emplace<UpsertMaterial>(
        MaterialId{id_val},
        MaterialDesc{
            .name = name != nullptr ? name : "Diffuse",
            .shader = std::move(graph)});
    if (!builder->database.apply(delta).committed) {
        return 0u;
    }
    builder->diffuse_color_nodes.emplace(id_val, diff);
    return id_val;
}

uint64_t psycles_core_scene_builder_add_emissive_material(
    PsyclesCoreSceneBuilder *builder,
    const char *name,
    float r,
    float g,
    float b,
    float strength) {
    if (builder == nullptr) return 0u;
    using namespace psycles::contract;
    using namespace psycles::compiler;
    const auto id_val = builder->next_id++;
    ShaderGraph graph;
    const auto em = graph.add_node(node_type::emission, "Emission");
    (void)graph.set_input(em, "Color", SocketValue::color({r, g, b}));
    (void)graph.set_input(em, "Strength", SocketValue::floating(strength));
    graph.set_root(ShaderDomain::surface,
                   OutputRef{.node = em, .socket = "Closure"});

    SceneDelta delta{.base_revision = builder->database.snapshot().revision};
    delta.emplace<UpsertMaterial>(
        MaterialId{id_val},
        MaterialDesc{
            .name = name != nullptr ? name : "Emission",
            .shader = std::move(graph)});
    return builder->database.apply(delta).committed ? id_val : 0u;
}

uint64_t psycles_core_scene_builder_set_background_color(
    PsyclesCoreSceneBuilder *builder,
    float r,
    float g,
    float b,
    float strength) {
    if (builder == nullptr) return 0u;
    using namespace psycles::contract;
    using namespace psycles::compiler;
    const auto id_val = builder->next_id++;
    ShaderGraph graph;
    const auto bg = graph.add_node(node_type::background, "Background");
    (void)graph.set_input(bg, "Color", SocketValue::color({r, g, b}));
    (void)graph.set_input(bg, "Strength", SocketValue::floating(strength));
    graph.set_root(ShaderDomain::surface,
                   OutputRef{.node = bg, .socket = "Closure"});

    SceneDelta delta{.base_revision = builder->database.snapshot().revision};
    delta.emplace<UpsertMaterial>(
        MaterialId{id_val},
        MaterialDesc{.name = "World", .shader = std::move(graph)});
    delta.emplace<SetWorldShader>(MaterialId{id_val});
    return builder->database.apply(delta).committed ? id_val : 0u;
}

namespace {

uint64_t commit_builder_material(
    PsyclesCoreSceneBuilder *builder,
    psycles::contract::MaterialDesc material) {
    if (builder == nullptr) return 0u;
    using namespace psycles::contract;
    const auto id_val = builder->next_id++;
    SceneDelta delta{.base_revision = builder->database.snapshot().revision};
    delta.emplace<UpsertMaterial>(MaterialId{id_val}, std::move(material));
    return builder->database.apply(delta).committed ? id_val : 0u;
}

}// namespace

uint64_t psycles_core_scene_builder_add_pbr_material(
    PsyclesCoreSceneBuilder *builder,
    const char *name,
    float r,
    float g,
    float b,
    float metallic,
    float roughness,
    float ior,
    float transmission,
    float dispersion_abbe,
    float emission_r,
    float emission_g,
    float emission_b,
    float emission_strength) {
    if (builder == nullptr) return 0u;
    const psycles::compiler::DirectMaterialBuilder dmb;
    return commit_builder_material(
        builder,
        dmb.build_pbr({
            .name = name != nullptr ? name : "PbrMaterial",
            .base_color = {r, g, b},
            .metallic = metallic,
            .roughness = roughness,
            .ior = ior,
            .transmission = transmission,
            .emission_color = {emission_r, emission_g, emission_b},
            .emission_strength = emission_strength,
            .dispersion_abbe = dispersion_abbe}));
}

uint64_t psycles_core_scene_builder_add_dispersive_glass_material(
    PsyclesCoreSceneBuilder *builder,
    const char *name,
    float r,
    float g,
    float b,
    float roughness,
    float ior,
    float abbe_number) {
    if (builder == nullptr) return 0u;
    const psycles::compiler::DirectMaterialBuilder dmb;
    return commit_builder_material(
        builder,
        dmb.build_dispersive_glass({
            .name = name != nullptr ? name : "DispersiveGlass",
            .color = {r, g, b},
            .roughness = roughness,
            .ior = ior,
            .abbe_number = abbe_number}));
}

uint64_t psycles_core_scene_builder_add_conductor_material(
    PsyclesCoreSceneBuilder *builder,
    const char *name,
    float base_r,
    float base_g,
    float base_b,
    float edge_r,
    float edge_g,
    float edge_b,
    float roughness) {
    if (builder == nullptr) return 0u;
    const psycles::compiler::DirectMaterialBuilder dmb;
    return commit_builder_material(
        builder,
        dmb.build_conductor({
            .name = name != nullptr ? name : "Conductor",
            .use_physical_nk = false,
            .base_color = {base_r, base_g, base_b},
            .edge_tint = {edge_r, edge_g, edge_b},
            .roughness = roughness}));
}

uint64_t psycles_core_scene_builder_add_thin_film_material(
    PsyclesCoreSceneBuilder *builder,
    const char *name,
    float r,
    float g,
    float b,
    float roughness,
    float base_ior,
    float film_thickness_nm,
    float film_ior,
    uint8_t metallic_substrate) {
    if (builder == nullptr) return 0u;
    const psycles::compiler::DirectMaterialBuilder dmb;
    return commit_builder_material(
        builder,
        dmb.build_thin_film({
            .name = name != nullptr ? name : "ThinFilm",
            .metallic_substrate = metallic_substrate != 0u,
            .base_color = {r, g, b},
            .roughness = roughness,
            .base_ior = base_ior,
            .film_thickness_nm = film_thickness_nm,
            .film_ior = film_ior}));
}

uint64_t psycles_core_scene_builder_add_principled_volume_material(
    PsyclesCoreSceneBuilder *builder,
    const char *name,
    float r,
    float g,
    float b,
    float density,
    float anisotropy,
    float absorption_r,
    float absorption_g,
    float absorption_b) {
    if (builder == nullptr) return 0u;
    const psycles::compiler::DirectMaterialBuilder dmb;
    return commit_builder_material(
        builder,
        dmb.build_principled_volume({
            .name = name != nullptr ? name : "PrincipledVolume",
            .color = {r, g, b},
            .density = density,
            .anisotropy = anisotropy,
            .absorption_color = {absorption_r, absorption_g, absorption_b}}));
}

uint64_t psycles_core_scene_builder_add_random_walk_sss_material(
    PsyclesCoreSceneBuilder *builder,
    const char *name,
    float r,
    float g,
    float b,
    float scale,
    float radius_r,
    float radius_g,
    float radius_b,
    float ior,
    float roughness) {
    if (builder == nullptr) return 0u;
    const psycles::compiler::DirectMaterialBuilder dmb;
    return commit_builder_material(
        builder,
        dmb.build_random_walk_sss({
            .name = name != nullptr ? name : "RandomWalkSSS",
            .color = {r, g, b},
            .scale = scale,
            .radius = {radius_r, radius_g, radius_b},
            .ior = ior,
            .roughness = roughness}));
}

uint64_t psycles_core_scene_builder_add_mesh(
    PsyclesCoreSceneBuilder *builder,
    const PsyclesCoreMeshDesc *mesh) {
    if (builder == nullptr || mesh == nullptr ||
        mesh->positions_xyz == nullptr || mesh->triangles_u32 == nullptr ||
        mesh->vertex_count == 0u || mesh->triangle_count == 0u) {
        return 0u;
    }
    using namespace psycles::contract;
    const auto id_val = builder->next_id++;
    TriangleMeshDesc desc;
    desc.name = mesh->name != nullptr ? mesh->name : "Mesh";
    desc.positions.resize(mesh->vertex_count);
    for (std::size_t i = 0u; i < mesh->vertex_count; ++i) {
        desc.positions[i] = {
            mesh->positions_xyz[i * 3u + 0u],
            mesh->positions_xyz[i * 3u + 1u],
            mesh->positions_xyz[i * 3u + 2u]};
    }
    if (mesh->normals_xyz != nullptr && mesh->normal_count > 0u) {
        desc.normals.domain = MeshAttributeDomain::point;
        desc.normals.values.resize(mesh->normal_count);
        for (std::size_t i = 0u; i < mesh->normal_count; ++i) {
            desc.normals.values[i] = {
                mesh->normals_xyz[i * 3u + 0u],
                mesh->normals_xyz[i * 3u + 1u],
                mesh->normals_xyz[i * 3u + 2u]};
        }
    }
    if (mesh->uvs_xy != nullptr && mesh->uv_count > 0u) {
        desc.uv.domain = MeshAttributeDomain::point;
        desc.uv.values.resize(mesh->uv_count);
        for (std::size_t i = 0u; i < mesh->uv_count; ++i) {
            desc.uv.values[i] = {
                mesh->uvs_xy[i * 2u + 0u],
                mesh->uvs_xy[i * 2u + 1u]};
        }
    }
    desc.triangles.resize(mesh->triangle_count);
    for (std::size_t i = 0u; i < mesh->triangle_count; ++i) {
        desc.triangles[i] = {
            mesh->triangles_u32[i * 3u + 0u],
            mesh->triangles_u32[i * 3u + 1u],
            mesh->triangles_u32[i * 3u + 2u]};
    }
    if (mesh->triangle_material_slots != nullptr) {
        desc.triangle_material_slots.assign(
            mesh->triangle_material_slots,
            mesh->triangle_material_slots + mesh->triangle_count);
    }
    if (mesh->material_ids != nullptr && mesh->material_slot_count > 0u) {
        desc.material_slots.reserve(mesh->material_slot_count);
        for (std::size_t i = 0u; i < mesh->material_slot_count; ++i) {
            desc.material_slots.emplace_back(MaterialId{mesh->material_ids[i]});
        }
    }

    SceneDelta delta{.base_revision = builder->database.snapshot().revision};
    delta.emplace<UpsertGeometry>(GeometryId{id_val}, std::move(desc));
    return builder->database.apply(delta).committed ? id_val : 0u;
}

uint64_t psycles_core_scene_builder_add_instance(
    PsyclesCoreSceneBuilder *builder,
    const char *name,
    uint64_t geometry_id,
    const float *transform_col_major_16) {
    if (builder == nullptr || geometry_id == 0u) return 0u;
    using namespace psycles::contract;
    const auto id_val = builder->next_id++;
    InstanceDesc desc;
    desc.name = name != nullptr ? name : "Instance";
    desc.geometry = GeometryId{geometry_id};
    if (transform_col_major_16 != nullptr) {
        for (std::size_t i = 0u; i < 16u; ++i) {
            desc.transform.elements[i] = transform_col_major_16[i];
        }
    }
    SceneDelta delta{.base_revision = builder->database.snapshot().revision};
    delta.emplace<UpsertInstance>(InstanceId{id_val}, std::move(desc));
    return builder->database.apply(delta).committed ? id_val : 0u;
}

uint64_t psycles_core_scene_builder_add_point_light(
    PsyclesCoreSceneBuilder *builder,
    const char *name,
    float x,
    float y,
    float z,
    float r,
    float g,
    float b,
    float power,
    float radius) {
    if (builder == nullptr) return 0u;
    using namespace psycles::contract;
    const auto id_val = builder->next_id++;
    LightDesc light;
    light.name = name != nullptr ? name : "PointLight";
    light.type = LightType::point;
    light.transform.elements = {
        1.0f, 0.0f, 0.0f, 0.0f,
        0.0f, 1.0f, 0.0f, 0.0f,
        0.0f, 0.0f, 1.0f, 0.0f,
        x, y, z, 1.0f};
    light.color = {r, g, b};
    light.power = power;
    light.size = std::max(radius, 0.0f);
    SceneDelta delta{.base_revision = builder->database.snapshot().revision};
    delta.emplace<UpsertLight>(LightId{id_val}, std::move(light));
    return builder->database.apply(delta).committed ? id_val : 0u;
}

uint64_t psycles_core_scene_builder_add_area_light(
    PsyclesCoreSceneBuilder *builder,
    const char *name,
    const float *transform_col_major_16,
    float r,
    float g,
    float b,
    float power,
    float size_x,
    float size_y) {
    if (builder == nullptr) return 0u;
    using namespace psycles::contract;
    const auto id_val = builder->next_id++;
    LightDesc light;
    light.name = name != nullptr ? name : "AreaLight";
    light.type = LightType::area;
    if (transform_col_major_16 != nullptr) {
        for (std::size_t i = 0u; i < 16u; ++i) {
            light.transform.elements[i] = transform_col_major_16[i];
        }
    }
    light.color = {r, g, b};
    light.power = power;
    light.size = std::max(size_x, 1.0e-4f);
    light.size_y = std::max(size_y, 1.0e-4f);
    SceneDelta delta{.base_revision = builder->database.snapshot().revision};
    delta.emplace<UpsertLight>(LightId{id_val}, std::move(light));
    return builder->database.apply(delta).committed ? id_val : 0u;
}

uint64_t psycles_core_scene_builder_set_camera(
    PsyclesCoreSceneBuilder *builder,
    const PsyclesCoreCameraDesc *camera) {
    if (builder == nullptr || camera == nullptr) return 0u;
    using namespace psycles::contract;
    const auto id_val = builder->next_id++;
    auto desc = convert_camera(*camera);
    SceneDelta delta{.base_revision = builder->database.snapshot().revision};
    delta.emplace<UpsertCamera>(CameraId{id_val}, desc);
    delta.emplace<SetActiveCamera>(CameraId{id_val});
    if (!builder->database.apply(delta).committed) {
        return 0u;
    }
    builder->default_camera = desc;
    return id_val;
}

PsyclesCoreScene *psycles_core_scene_compile(
    PsyclesCoreEngine *engine,
    PsyclesCoreSceneBuilder *builder,
    char *err_buf,
    size_t err_cap) {
    write_cstr(err_buf, err_cap, "");
    try {
        if (engine == nullptr || !engine->impl || !engine->impl->renderer ||
            builder == nullptr) {
            write_cstr(err_buf, err_cap, "engine or builder is null");
            return nullptr;
        }
        auto compiled =
            engine->impl->renderer->compile_scene(builder->database.snapshot());
        if (!compiled.ok() || !compiled.scene) {
            std::ostringstream oss;
            for (const auto &d : compiled.diagnostics) {
                if (oss.tellp() > 0) oss << "; ";
                oss << d.message;
            }
            write_cstr(
                err_buf, err_cap,
                oss.str().empty() ? "scene compilation failed" : oss.str());
            return nullptr;
        }
        auto scene = std::make_shared<CoreSceneImpl>();
        scene->engine = engine->impl;
        scene->database = psycles::contract::SceneDatabase{
            builder->database.snapshot()};
        scene->diffuse_color_nodes = builder->diffuse_color_nodes;
        scene->default_camera = builder->default_camera;
        scene->compiled = std::move(compiled.scene);
        return new PsyclesCoreScene{.impl = std::move(scene)};
    } catch (const std::exception &e) {
        write_cstr(err_buf, err_cap, e.what());
        return nullptr;
    } catch (...) {
        write_cstr(err_buf, err_cap, "unknown error compiling scene");
        return nullptr;
    }
}

int psycles_core_scene_set_camera(
    PsyclesCoreScene *scene,
    uint64_t camera_id,
    const PsyclesCoreCameraDesc *camera,
    PsyclesCoreSceneUpdateStats *out_stats,
    char *err_buf,
    size_t err_cap) {
    write_cstr(err_buf, err_cap, "");
    try {
        if (scene == nullptr || !scene->impl || !scene->impl->compiled ||
            camera == nullptr) {
            write_cstr(err_buf, err_cap, "invalid scene or camera argument");
            return -1;
        }
        std::scoped_lock lock{scene->impl->scene_mutex};
        auto desc = convert_camera(*camera);
        psycles::contract::SceneDelta delta{
            .base_revision = scene->impl->database.snapshot().revision};
        delta.emplace<psycles::contract::UpsertCamera>(
            psycles::contract::CameraId{camera_id}, desc);
        delta.emplace<psycles::contract::SetActiveCamera>(
            psycles::contract::CameraId{camera_id});
        const int rc = commit_and_apply_delta(
            *scene->impl, std::move(delta), out_stats, err_buf, err_cap);
        if (rc > 0) {
            scene->impl->default_camera = desc;
        }
        return rc;
    } catch (const std::exception &e) {
        write_cstr(err_buf, err_cap, e.what());
        return -1;
    }
}

int psycles_core_scene_set_instance_transform(
    PsyclesCoreScene *scene,
    uint64_t instance_id,
    const float *transform_col_major_16,
    PsyclesCoreSceneUpdateStats *out_stats,
    char *err_buf,
    size_t err_cap) {
    write_cstr(err_buf, err_cap, "");
    try {
        if (scene == nullptr || !scene->impl || !scene->impl->compiled ||
            transform_col_major_16 == nullptr) {
            write_cstr(err_buf, err_cap, "invalid scene or instance argument");
            return -1;
        }
        std::scoped_lock lock{scene->impl->scene_mutex};
        const auto &snap = scene->impl->database.snapshot();
        const auto it =
            snap.instances.find(psycles::contract::InstanceId{instance_id});
        if (it == snap.instances.end()) {
            write_cstr(err_buf, err_cap, "instance id not found");
            return -1;
        }
        auto updated_inst = it->second;
        for (std::size_t i = 0u; i < 16u; ++i) {
            updated_inst.transform.elements[i] = transform_col_major_16[i];
        }
        psycles::contract::SceneDelta delta{.base_revision = snap.revision};
        delta.emplace<psycles::contract::UpsertInstance>(
            psycles::contract::InstanceId{instance_id},
            std::move(updated_inst));
        return commit_and_apply_delta(
            *scene->impl, std::move(delta), out_stats, err_buf, err_cap);
    } catch (const std::exception &e) {
        write_cstr(err_buf, err_cap, e.what());
        return -1;
    }
}

int psycles_core_scene_set_diffuse_material_color(
    PsyclesCoreScene *scene,
    uint64_t material_id,
    float r,
    float g,
    float b,
    PsyclesCoreSceneUpdateStats *out_stats,
    char *err_buf,
    size_t err_cap) {
    write_cstr(err_buf, err_cap, "");
    try {
        if (scene == nullptr || !scene->impl || !scene->impl->compiled) {
            write_cstr(err_buf, err_cap, "invalid scene argument");
            return -1;
        }
        std::scoped_lock lock{scene->impl->scene_mutex};
        const auto &snap = scene->impl->database.snapshot();
        const auto mit =
            snap.materials.find(psycles::contract::MaterialId{material_id});
        const auto nit = scene->impl->diffuse_color_nodes.find(material_id);
        if (mit == snap.materials.end() ||
            nit == scene->impl->diffuse_color_nodes.end()) {
            write_cstr(err_buf, err_cap, "diffuse material id not found");
            return -1;
        }
        auto mat = mit->second;
        (void)mat.shader.set_input(
            nit->second,
            "Color",
            psycles::contract::SocketValue::color({r, g, b}));
        psycles::contract::SceneDelta delta{.base_revision = snap.revision};
        delta.emplace<psycles::contract::UpsertMaterial>(
            psycles::contract::MaterialId{material_id}, std::move(mat));
        return commit_and_apply_delta(
            *scene->impl, std::move(delta), out_stats, err_buf, err_cap);
    } catch (const std::exception &e) {
        write_cstr(err_buf, err_cap, e.what());
        return -1;
    }
}

int psycles_core_scene_set_point_light(
    PsyclesCoreScene *scene,
    uint64_t light_id,
    float x,
    float y,
    float z,
    float r,
    float g,
    float b,
    float power,
    float radius,
    PsyclesCoreSceneUpdateStats *out_stats,
    char *err_buf,
    size_t err_cap) {
    write_cstr(err_buf, err_cap, "");
    try {
        if (scene == nullptr || !scene->impl || !scene->impl->compiled) {
            write_cstr(err_buf, err_cap, "invalid scene argument");
            return -1;
        }
        std::scoped_lock lock{scene->impl->scene_mutex};
        const auto &snap = scene->impl->database.snapshot();
        const auto it =
            snap.lights.find(psycles::contract::LightId{light_id});
        if (it == snap.lights.end()) {
            write_cstr(err_buf, err_cap, "light id not found");
            return -1;
        }
        auto light = it->second;
        light.transform.elements[12u] = x;
        light.transform.elements[13u] = y;
        light.transform.elements[14u] = z;
        light.color = {r, g, b};
        light.power = power;
        light.size = std::max(radius, 0.0f);
        psycles::contract::SceneDelta delta{.base_revision = snap.revision};
        delta.emplace<psycles::contract::UpsertLight>(
            psycles::contract::LightId{light_id}, std::move(light));
        return commit_and_apply_delta(
            *scene->impl, std::move(delta), out_stats, err_buf, err_cap);
    } catch (const std::exception &e) {
        write_cstr(err_buf, err_cap, e.what());
        return -1;
    }
}

uint64_t psycles_core_scene_blas_build_count(const PsyclesCoreScene *scene) {
    if (scene == nullptr || !scene->impl || !scene->impl->compiled) return 0u;
    return scene->impl->compiled->blas_build_count();
}

uint64_t psycles_core_scene_tlas_build_count(const PsyclesCoreScene *scene) {
    if (scene == nullptr || !scene->impl || !scene->impl->compiled) return 0u;
    return scene->impl->compiled->tlas_build_count();
}

void psycles_core_scene_destroy(PsyclesCoreScene *scene) { delete scene; }

PsyclesCoreSession *psycles_core_session_create(
    PsyclesCoreEngine *engine,
    PsyclesCoreScene *scene,
    const PsyclesCoreRenderParams *params,
    char *err_buf,
    size_t err_cap) {
    write_cstr(err_buf, err_cap, "");
    try {
        if (engine == nullptr || !engine->impl || !engine->impl->renderer ||
            scene == nullptr || !scene->impl || !scene->impl->compiled) {
            write_cstr(err_buf, err_cap, "engine or scene is null");
            return nullptr;
        }
        const auto settings = make_render_settings(params);
        auto sess = std::make_shared<CoreSessionImpl>();
        sess->scene = scene->impl;
        sess->settings = settings;
        sess->session = engine->impl->renderer->create_session(
            *scene->impl->compiled, settings);
        if (!sess->session) {
            write_cstr(err_buf, err_cap, "create_session returned null");
            return nullptr;
        }
        return new PsyclesCoreSession{.impl = std::move(sess)};
    } catch (const std::exception &e) {
        write_cstr(err_buf, err_cap, e.what());
        return nullptr;
    } catch (...) {
        write_cstr(err_buf, err_cap, "unknown error creating session");
        return nullptr;
    }
}

int psycles_core_session_update_camera(
    PsyclesCoreSession *session,
    const PsyclesCoreCameraDesc *camera,
    const PsyclesCoreRenderParams *params,
    char *err_buf,
    size_t err_cap) {
    write_cstr(err_buf, err_cap, "");
    try {
        if (session == nullptr || !session->impl || !session->impl->session ||
            !session->impl->scene || camera == nullptr) {
            write_cstr(err_buf, err_cap, "invalid session or camera");
            return -1;
        }
        std::scoped_lock lock{session->impl->op_mutex};
        session->impl->cancelled.store(false);
        const auto settings =
            params != nullptr ? make_render_settings(params)
                              : session->impl->settings;
        session->impl->settings = settings;
        const bool ok = session->impl->session->update_camera(
            convert_camera(*camera), settings);
        if (!ok) {
            write_cstr(err_buf, err_cap, "update_camera returned false");
            return -1;
        }
        return 1;
    } catch (const std::exception &e) {
        write_cstr(err_buf, err_cap, e.what());
        return -1;
    }
}

int psycles_core_session_reset(
    PsyclesCoreSession *session,
    const PsyclesCoreRenderParams *params,
    char *err_buf,
    size_t err_cap) {
    write_cstr(err_buf, err_cap, "");
    try {
        if (session == nullptr || !session->impl || !session->impl->session) {
            write_cstr(err_buf, err_cap, "session is null");
            return -1;
        }
        std::scoped_lock lock{session->impl->op_mutex};
        session->impl->cancelled.store(false);
        if (params != nullptr) {
            session->impl->settings = make_render_settings(params);
        }
        session->impl->session->reset(session->impl->settings);
        return 1;
    } catch (const std::exception &e) {
        write_cstr(err_buf, err_cap, e.what());
        return -1;
    }
}

int psycles_core_session_render_samples(
    PsyclesCoreSession *session,
    uint32_t sample_first,
    uint32_t sample_count,
    uint32_t total_samples,
    uint8_t flip_y,
    char *err_buf,
    size_t err_cap) {
    write_cstr(err_buf, err_cap, "");
    try {
        if (session == nullptr || !session->impl || !session->impl->session) {
            write_cstr(err_buf, err_cap, "session is null");
            return -1;
        }
        std::scoped_lock lock{session->impl->op_mutex};
        session->impl->sink.set_flip_y(flip_y != 0u);
        const bool ok = session->impl->session->render_samples(
            psycles::contract::SampleRange{.first = sample_first,
                                           .count = sample_count,
                                           .offset = 0u,
                                           .total = total_samples},
            session->impl->sink);
        if (session->impl->cancelled.load() ||
            session->impl->sink.cancelled()) {
            return 0;
        }
        if (!ok) {
            write_cstr(err_buf, err_cap, "render_samples returned false");
            return -1;
        }
        return 1;
    } catch (const std::exception &e) {
        write_cstr(err_buf, err_cap, e.what());
        return -1;
    }
}

int psycles_core_session_get_combined_rgba(
    const PsyclesCoreSession *session,
    const float **out_ptr,
    uint32_t *out_width,
    uint32_t *out_height) {
    if (session == nullptr || !session->impl ||
        session->impl->sink.rgba().empty()) {
        return 0;
    }
    if (out_ptr != nullptr) *out_ptr = session->impl->sink.rgba().data();
    if (out_width != nullptr) *out_width = session->impl->sink.width();
    if (out_height != nullptr) *out_height = session->impl->sink.height();
    return 1;
}

uint64_t psycles_core_session_executor_build_count(
    const PsyclesCoreSession *session) {
    if (session == nullptr || !session->impl || !session->impl->session) {
        return 0u;
    }
    return session->impl->session->executor_build_count();
}

void psycles_core_session_cancel(PsyclesCoreSession *session) {
    if (session != nullptr && session->impl) {
        session->impl->cancelled.store(true);
        if (session->impl->session) {
            session->impl->session->cancel();
        }
    }
}

void psycles_core_session_destroy(PsyclesCoreSession *session) {
    delete session;
}

void psycles_core_shutdown_runtime(void) {
    psycles::shutdown_parallel_pool();
}

} // extern "C"
