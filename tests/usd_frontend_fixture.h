#pragma once

#include <psycles/compiler/graph/core_nodes.h>
#include <psycles/scene/compound_lens.h>
#include <psycles/render/lenses/calibration.h>
#include <psycles/render/lenses/table.h>
#include <psycles/scene/render.h>
#include <psycles/scene/scene.h>
#include <psycles/bridge/usd/import/scene_loader.h>
#include <psycles/bridge/usd/import/space.h>
#include <psycles/io/image.h>

#if defined(PSYCLES_WITH_OPENIMAGEIO)
#include "native_exr_fixture.h"
#endif
#include <psycles/platform/device_execution.h>
#include <psycles/render/schedule/renderer.h>

#include <algorithm>
#include <array>
#include <charconv>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <utility>
#include <memory>
#include <set>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include <luisa/runtime/context.h>
#include <luisa/runtime/rtx/accel.h>

#if defined(PSYCLES_HAS_PTEX)
#include <Ptexture.h>
#endif

namespace psycles::test_support::usd_import {

namespace fs = std::filesystem;
using namespace psycles::scene;
using namespace psycles::adapter::usd;
using namespace psycles::render;

inline void expect(bool condition, const std::string &message) {
    if (!condition) {
        std::cerr << "test_luisa_frontend_usd FAIL: " << message << std::endl;
        throw std::runtime_error{message};
    }
}

[[nodiscard]] inline std::vector<float> render_frame(RenderSession &session,
                                              const RenderSettings &settings,
                                              std::uint32_t samples = 8u) {
    psycles::io::MemoryOutputSink sink;
    expect(session.render_samples(
               SampleRange{.first = 0u, .count = samples, .offset = 0u, .total = samples},
               sink),
           "render_samples failed");
    const auto *combined = sink.find(PassKind::combined);
    expect(combined != nullptr, "Combined pass missing");
    expect(combined->extent.width == settings.full_extent.width &&
               combined->extent.height == settings.full_extent.height,
           "rendered extent mismatch");
    for (const float v : combined->pixels) {
        expect(std::isfinite(v), "non-finite pixel in USD render");
    }
    return combined->pixels;
}

[[nodiscard]] inline double mean_lum(const std::vector<float> &rgba) {
    const std::size_t n = rgba.size() / 4u;
    double sum = 0.0;
    for (std::size_t i = 0u; i < n; ++i) {
        sum += (static_cast<double>(rgba[i * 4u + 0u]) +
                static_cast<double>(rgba[i * 4u + 1u]) +
                static_cast<double>(rgba[i * 4u + 2u])) /
               3.0;
    }
    return sum / static_cast<double>(n);
}

[[nodiscard]] inline double mean_abs_diff(const std::vector<float> &a,
                                   const std::vector<float> &b) {
    expect(a.size() == b.size(), "frame buffer size mismatch");
    const std::size_t n = a.size() / 4u;
    double sum = 0.0;
    for (std::size_t i = 0u; i < n; ++i) {
        sum += std::abs(a[i * 4u + 0u] - b[i * 4u + 0u]) +
               std::abs(a[i * 4u + 1u] - b[i * 4u + 1u]) +
               std::abs(a[i * 4u + 2u] - b[i * 4u + 2u]);
    }
    return sum / static_cast<double>(n * 3u);
}

[[nodiscard]] inline double rgb_rmse(const std::vector<float> &a,
                              const std::vector<float> &b) {
    expect(a.size() == b.size(), "rgb_rmse buffer size mismatch");
    const std::size_t n = a.size() / 4u;
    double sq_sum = 0.0;
    for (std::size_t i = 0u; i < n; ++i) {
        for (std::size_t c = 0u; c < 3u; ++c) {
            const double d = static_cast<double>(a[i * 4u + c]) -
                             static_cast<double>(b[i * 4u + c]);
            sq_sum += d * d;
        }
    }
    return std::sqrt(sq_sum / static_cast<double>(n * 3u));
}

[[nodiscard]] inline double rgb_max_abs_diff(const std::vector<float> &a,
                                      const std::vector<float> &b) {
    expect(a.size() == b.size(), "rgb_max_abs_diff buffer size mismatch");
    const std::size_t n = a.size() / 4u;
    double m = 0.0;
    for (std::size_t i = 0u; i < n; ++i) {
        for (std::size_t c = 0u; c < 3u; ++c) {
            m = std::max(m, std::abs(static_cast<double>(a[i * 4u + c]) -
                                     static_cast<double>(b[i * 4u + c])));
        }
    }
    return m;
}

[[nodiscard]] inline std::uint64_t parse_json_u64_field(
    const std::string &json, std::string_view key) {
    const std::string pat = "\"" + std::string{key} + "\":";
    const std::size_t pos = json.find(pat);
    expect(pos != std::string::npos,
           "missing JSON key '" + std::string{key} + "' in: " + json);
    std::size_t cur = pos + pat.size();
    while (cur < json.size() &&
           (json[cur] == ' ' || json[cur] == '\t')) {
        ++cur;
    }
    std::uint64_t val = 0ull;
    const auto [ptr, ec] = std::from_chars(
        json.data() + cur, json.data() + json.size(), val);
    expect(ec == std::errc{},
           "failed to parse u64 for JSON key '" + std::string{key} + "'");
    return val;
}

#if defined(PSYCLES_HAS_PTEX)
void test_dense_displaced_cage(const std::filesystem::path &dir);
void test_partitioned_ptex_face_offsets(const std::filesystem::path &dir,
                                        luisa::compute::Device &device);
#endif

#ifdef PSYCLES_HAS_OPENUSD
void test_usd_compound_lens(const std::filesystem::path &dir);
void test_ptex_face_primvars(const std::filesystem::path &dir);
void check_generated_cage_normals(const std::filesystem::path &dir);
void check_sampled_import(const std::filesystem::path &dir);
void check_light_link_membership(const std::filesystem::path &dir);
void check_dome_visibility(const std::filesystem::path &dir);
void check_orthographic_units(const std::filesystem::path &dir);
void check_dome_basis(const std::filesystem::path &dir);
void check_stage_selection(const std::filesystem::path &dir);
void check_nodegraph_lux_and_dof(const std::filesystem::path &dir);
void check_strict_and_pre_subdiv(const std::filesystem::path &dir);
void check_authored_uniform_iterations(const std::filesystem::path &dir);
void check_pi_two_tier_dedup_and_lod(const std::filesystem::path &dir);
void check_camera_visibility_and_ptex_cli(
    const std::filesystem::path &dir,
    const char *argv0);
void check_usd_same_scene_animation(
    const std::filesystem::path &dir,
    luisa::compute::Device &device,
    const std::string &backend);
void check_usd_lux_area_normalization(const std::filesystem::path &dir);
void check_materialx_surface_context(const std::filesystem::path &dir);
void check_mdl_and_mtlx_ingestion(
    const std::filesystem::path &dir,
    luisa::compute::Device *compile_device = nullptr);
void check_banked_svm_geometry_buffers(
    const std::filesystem::path &dir,
    luisa::compute::Device &device);
void check_omniverse_ray_visibility_primvars(
    const std::filesystem::path &dir,
    luisa::compute::Device &device);
void check_mdl_overloaded_subid_and_unmerged_st(
    const std::filesystem::path &dir,
    luisa::compute::Device *device);
void check_cylinder_light(const std::filesystem::path &dir);
void check_default_mesh_uv(const std::filesystem::path &dir);
void check_share_identical_meshes(const std::filesystem::path &dir);
void check_render_purposes(const std::filesystem::path &dir);
void check_basis_curve_domains(const std::filesystem::path &dir);
void check_cubic_nurbs(const std::filesystem::path &dir);

void exercise_primvars_and_instances(
    const fs::path &tmp_dir, LuisaPathTracerBackend &renderer);

void exercise_volumes_and_lighting(
    const fs::path &tmp_dir, LuisaPathTracerBackend &renderer,
    bool scalar_cpu);

void exercise_partition_parity(
    const fs::path &tmp_dir, luisa::compute::Device &device,
    const LuisaPathTracerOptions &options, const std::string &backend, bool has_static_tlas);
#endif

} // namespace psycles::test_support::usd_import
