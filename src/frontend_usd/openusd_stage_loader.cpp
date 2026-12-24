#include "adaptive_subdivision.h"
#include "openvdb_dense_reader.h"
#include "usd_basis_curves.h"

#include <psycles/frontend_usd/usd_scene_loader.h>

#include <psycles/compiler/core_nodes.h>
#include <psycles/compiler/direct_material_builder.h>
#include <psycles/compiler/usd_material_frontend.h>
#include <psycles/contract/shader_graph.h>
#include <psycles/core/parallel.h>

#include <algorithm>
#include <array>
#include <bit>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <new>
#include <map>
#include <mutex>
#include <optional>
#include <ostream>
#include <set>
#include <sstream>
#include <string>
#include <string_view>
#include <thread>
#include <tuple>
#include <type_traits>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include <psycles/io/image_path.h>
#include <psycles/io/lens_prescription.h>
#include "usd_camera_optics.h"

#ifdef PSYCLES_HAS_OPENUSD

#if defined(__clang__)
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
#pragma clang diagnostic ignored "-Wunused-parameter"
#pragma clang diagnostic ignored "-Wconversion"
#pragma clang diagnostic ignored "-Wsign-conversion"
#pragma clang diagnostic ignored "-Wmissing-field-initializers"
#pragma clang diagnostic ignored "-Wgnu-zero-variadic-macro-arguments"
#elif defined(_MSC_VER)
#pragma warning(push)
#pragma warning(disable : 4100 4127 4244 4267 4305 4996)
#endif

#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifdef _WIN32
#include <windows.h>
#else
#include <time.h>
#endif

#include <pxr/pxr.h>
#include <pxr/base/gf/matrix4d.h>
#include <pxr/base/gf/vec4f.h>
#include <pxr/base/gf/vec2f.h>
#include <pxr/base/gf/vec3d.h>
#include <pxr/base/gf/vec3f.h>
#include <pxr/base/tf/token.h>
#include <pxr/base/vt/array.h>
#include <pxr/base/vt/value.h>
#include <pxr/usd/ar/resolver.h>
#include <pxr/usd/ar/resolverContextBinder.h>
#include <pxr/usd/sdf/assetPath.h>
#include <pxr/usd/sdf/layer.h>
#include <pxr/usd/sdf/listOp.h>
#include <pxr/usd/sdf/path.h>
#include <pxr/usd/sdf/payload.h>
#include <pxr/usd/sdf/primSpec.h>
#include <pxr/usd/sdf/reference.h>
#include <pxr/usd/usd/collectionAPI.h>
#include <pxr/usd/usd/primRange.h>
#include <pxr/usd/usd/resolveInfo.h>
#include <pxr/usd/usd/stage.h>
#include <pxr/usd/usdGeom/basisCurves.h>
#include <pxr/usd/usdGeom/nurbsCurves.h>
#include <pxr/usd/usdRender/settings.h>
#include <pxr/usd/usdGeom/bboxCache.h>
#include <pxr/usd/usdGeom/camera.h>
#include <pxr/usd/usdGeom/imageable.h>
#include <pxr/usd/usdGeom/mesh.h>
#include <pxr/usd/usdGeom/metrics.h>
#include <pxr/usd/usdGeom/pointInstancer.h>
#include <pxr/usd/usdGeom/primvarsAPI.h>
#include <pxr/usd/usdGeom/subset.h>
#include <pxr/usd/usdGeom/tokens.h>
#include <pxr/usd/usdGeom/xformCache.h>
#include <pxr/usd/usdGeom/xformable.h>
#include <pxr/usd/usdLux/cylinderLight.h>
#include <pxr/usd/usdLux/diskLight.h>
#include <pxr/usd/usdLux/distantLight.h>
#include <pxr/usd/usdLux/domeLight.h>
#include <pxr/usd/usdLux/lightAPI.h>
#include <pxr/usd/usdLux/rectLight.h>
#include "usd_light_links.h"
#include <pxr/usd/usdLux/sphereLight.h>
#include <pxr/usd/usdLux/blackbody.h>
#include <pxr/usd/usdLux/shapingAPI.h>
#include <pxr/usd/usdShade/connectableAPI.h>
#include <pxr/usd/usdShade/input.h>
#include <pxr/usd/usdShade/material.h>
#include <pxr/usd/usdShade/materialBindingAPI.h>
#include <pxr/usd/usdShade/nodeGraph.h>
#include <pxr/usd/usdShade/output.h>
#include <pxr/usd/usdShade/shader.h>
#include <pxr/usd/usdShade/tokens.h>
#include <pxr/usd/usdShade/utils.h>
#include <pxr/usd/usdVol/openVDBAsset.h>
#include <pxr/usd/usdVol/volume.h>

#if defined(__clang__)
#pragma clang diagnostic pop
#elif defined(_MSC_VER)
#pragma warning(pop)
#endif

#ifdef PSYCLES_USD_HAS_OIIO
#if defined(__clang__)
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wconversion"
#pragma clang diagnostic ignored "-Wsign-conversion"
#pragma clang diagnostic ignored "-Wunused-parameter"
#endif
#include <OpenImageIO/filesystem.h>
#include <OpenImageIO/imagebuf.h>
#include <OpenImageIO/imagebufalgo.h>
#include <OpenImageIO/imageio.h>
#if defined(__clang__)
#pragma clang diagnostic pop
#endif
#endif

#endif// PSYCLES_HAS_OPENUSD

#ifdef PSYCLES_HAS_PTEX
#include <Ptexture.h>
#endif

namespace psycles::frontend_usd {

#ifdef PSYCLES_HAS_OPENUSD
namespace {

using namespace psycles::contract;
using namespace psycles::compiler;

// Exact deduplication for PointInstancer prototypes and unmerged static meshes.
// Candidate bucket hits always undergo full field-by-field verification.
class StaticMeshInterner {
    std::unordered_map<std::uint64_t, std::vector<std::size_t>> _buckets;

    template<typename T>
    static bool same(const std::vector<T> &a, const std::vector<T> &b) noexcept {
        static_assert(std::is_trivially_copyable_v<T>);
        return a.size() == b.size() &&
               (a.empty() || std::memcmp(a.data(), b.data(), a.size() * sizeof(T)) == 0);
    }

    template<typename T>
    static bool same(const contract::MeshAttribute<T> &a,
                     const contract::MeshAttribute<T> &b) noexcept {
        return a.domain == b.domain && same(a.values, b.values);
    }

    template<typename Map>
    static bool layers(const Map &a, const Map &b) noexcept {
        return std::equal(a.begin(), a.end(), b.begin(), b.end(), [](const auto &x, const auto &y) {
            return x.first == y.first && same(x.second, y.second);
        });
    }

    static bool equal(const contract::TriangleMeshDesc &a,
                      const contract::TriangleMeshDesc &b) noexcept {
        return a.material_slots == b.material_slots &&
               a.default_uv_available == b.default_uv_available &&
               a.default_color_attribute == b.default_color_attribute &&
               same(a.triangle_material_slots, b.triangle_material_slots) &&
               same(a.triangles, b.triangles) && same(a.positions, b.positions) &&
               same(a.normals, b.normals) && same(a.triangle_smooth, b.triangle_smooth) &&
               same(a.uv, b.uv) && same(a.uv_tangents, b.uv_tangents) &&
               layers(a.uv_layers, b.uv_layers) &&
               layers(a.uv_tangent_layers, b.uv_tangent_layers) &&
               same(a.generated, b.generated) && layers(a.color_attributes, b.color_attributes) &&
               layers(a.float_attributes, b.float_attributes) &&
               layers(a.float2_attributes, b.float2_attributes) &&
               layers(a.float3_attributes, b.float3_attributes) &&
               same(a.triangle_random_per_island, b.triangle_random_per_island) &&
               same(a.triangle_ptex_face_data, b.triangle_ptex_face_data) &&
               same(a.triangle_ptex_face_id, b.triangle_ptex_face_id) &&
               same(a.ptex_uv, b.ptex_uv);
    }

public:
    std::optional<contract::GeometryId> find_or_record(
        const contract::SceneDelta &delta,
        const contract::TriangleMeshDesc &mesh) {
        if (mesh.refinement || mesh.pointiness_source || mesh.generated_transform ||
            mesh.cycles_compat || mesh.uses_adaptive_subdivision ||
            !mesh.volume_grids.empty() || mesh.positions.empty()) {
            return std::nullopt;
        }
        std::uint64_t key = mesh.triangles.size();
        const auto mix = [&](std::uint64_t word) { key = (key ^ word) * 1099511628211ull; };
        mix(mesh.positions.size());
        for (auto id : mesh.material_slots) mix(id.value);
        for (auto i : {std::size_t{0}, mesh.positions.size() / 2u, mesh.positions.size() - 1u}) {
            const auto &p = mesh.positions[i];
            mix(std::bit_cast<std::uint32_t>(p.x));
            mix(std::bit_cast<std::uint32_t>(p.y));
            mix(std::bit_cast<std::uint32_t>(p.z));
        }
        auto &candidates = _buckets[key];
        for (auto idx : candidates) {
            const auto &entry = std::get<contract::UpsertGeometry>(delta.commands.at(idx));
            if (equal(entry.value, mesh)) return entry.id;
        }
        candidates.push_back(delta.commands.size());
        return std::nullopt;
    }
};

// Load-local accounting. The intervals cover the same span as parse_ms.
// Inner timers overlap (for instance lowering may load an image) and never
// sample individual PointInstancer placements, triangles or vertices.
struct UsdLoadProfile {
    using Clock = std::chrono::steady_clock;
    using Time = Clock::time_point;
    struct Metric {
        std::uint64_t calls{};
        Clock::duration elapsed{};
    };
    struct Scope {
        Metric *metric;
        Time start;
        ~Scope() {
            if (metric) {
                metric->elapsed += Clock::now() - start;
                ++metric->calls;
            }
        }
    };
    static bool enabled(const char *name) {
        const char *s = std::getenv(name);
        return s && std::string_view{s} == "1";
    }
    const bool fast = enabled("PSYCLES_USD_FAST_LOAD");
    const bool fast_materials = fast && enabled("PSYCLES_USD_FAST_MATERIALS");
    const bool active = fast || enabled("PSYCLES_USD_LOAD_PROFILE");
    Time start;
    std::vector<std::pair<const char *, Time>> intervals;
    Metric material, binding, extraction, overrides, lowering, image, mesh, curve, volume, transforms;
    std::uint64_t network_hits{}, network_copies{}, material_hits{}, overridden_inputs{};
    std::uint64_t material_batches{}, prepared_meshes{}, prepared_networks{};
    Clock::duration material_batch_time{}, mesh_batch_time{};
    std::uint64_t mesh_batches{}, batched_meshes{};
    std::unordered_set<std::thread::id> material_workers, pi_workers;
    std::uint64_t merge_reserves{}, merge_relocated_bytes{};
    std::uint64_t pi_hash_prefixes{}, pi_hash_reused_bytes{};
    std::uint64_t pi_chunk_reserves{}, pi_chunk_reserved_records{};
    std::uint64_t pi_command_reserves{}, pi_command_relocated_entries{};

    explicit UsdLoadProfile(Time begin) : start{begin} {}
    [[nodiscard]] Scope measure(Metric &m) const {
        return {active ? &m : nullptr, active ? Clock::now() : Time{}};
    }
    void finish(const char *name) {
        if (active) { intervals.emplace_back(name, Clock::now()); }
    }

    // Repeated reserve(size + n) on a large merge bucket can move all prior
    // elements on every append. Only capacity changes, never the append order.
    template<class T>
    void reserve_merge(std::vector<T> &dst, std::size_t additional) {
        const auto requested = dst.size() + additional;
        const auto capacity = dst.capacity();
        if (requested <= capacity) { return; }
        if (active) {
            ++merge_reserves;
            merge_relocated_bytes += dst.size() * sizeof(T);
        }
        const auto growth = fast ? std::min(capacity / 2, dst.max_size() - capacity) : 0u;
        dst.reserve(std::max(requested, capacity + growth));
    }

    void report(Time end, std::uint64_t placements) {
        if (!active) { return; }
        intervals.emplace_back("database_apply", end);
        const auto us = [](Clock::duration d) {
            return std::chrono::duration_cast<std::chrono::microseconds>(d).count();
        };
        std::ostringstream json;
        json << "{\"fast\":" << (fast ? "true" : "false")
             << ",\"parse_us\":" << us(end - start) << ",\"intervals\":[";
        Time previous = start;
        bool first = true;
        for (const auto &[name, stop] : intervals) {
            if (!first) { json << ','; }
            first = false;
            json << "{\"name\":\"" << name << "\",\"begin_us\":" << us(previous - start)
                 << ",\"end_us\":" << us(stop - start) << "}";
            previous = stop;
        }
        json << "],\"inclusive_scopes\":{";
        const auto metric = [&](const char *name, const Metric &m) {
            json << '"' << name << "\":{\"calls\":" << m.calls << ",\"us\":" << us(m.elapsed) << '}';
        };
        metric("material", material);
        json << ','; metric("binding", binding);
        // The reference path applies primvars inside graph extraction.
        auto graph_only = extraction;
        if (!fast) { graph_only.elapsed -= overrides.elapsed; }
        json << ','; metric("network_extract_excluding_overrides", graph_only);
        json << ','; metric("mesh_overrides", overrides);
        json << ','; metric("lower", lowering);
        json << ','; metric("load_image", image);
        json << ','; metric("convert_mesh", mesh);
        json << ','; metric("build_curves", curve);
        json << ','; metric("volume", volume);
        json << ','; metric("pi_transforms", transforms);
        json << "},\"network_hits\":" << network_hits
             << ",\"fast_materials\":" << (fast_materials ? "true" : "false")
             << ",\"material_batches\":" << material_batches
             << ",\"mesh_batches\":" << mesh_batches
             << ",\"batched_meshes\":" << batched_meshes
             << ",\"mesh_batch_wall_us\":" << us(mesh_batch_time)
             << ",\"material_workers\":" << material_workers.size()
             << ",\"pi_workers\":" << pi_workers.size()
             << ",\"prepared_meshes\":" << prepared_meshes
             << ",\"prepared_networks\":" << prepared_networks
             << ",\"material_batch_wall_us\":" << us(material_batch_time)
             << ",\"network_copies\":" << network_copies
             << ",\"overridden_inputs\":" << overridden_inputs
             << ",\"material_cache_hits\":" << material_hits
             << ",\"merge_reserve_allocations\":" << merge_reserves
             << ",\"merge_reserve_relocated_bytes\":" << merge_relocated_bytes
             << ",\"pi_chunk_initial_reserves\":" << pi_chunk_reserves
             << ",\"pi_chunk_initial_capacity_records\":" << pi_chunk_reserved_records
             << ",\"pi_command_reserves\":" << pi_command_reserves
             << ",\"pi_command_reserve_relocated_entries\":" << pi_command_relocated_entries
             << ",\"placement_hash_prefixes\":" << pi_hash_prefixes
             << ",\"placement_hash_reused_canonical_bytes\":" << pi_hash_reused_bytes
             << ",\"placement_hash_evaluations\":" << placements * (fast ? 1u : 2u) << '}';
        std::cout << "PSYCLES_USD_LOAD_PROFILE_JSON=" << json.str() << '\n';
    }
};

[[nodiscard]] bool is_apple_double(const std::filesystem::path &p) noexcept {
    const auto fn = p.filename().string();
    return fn.starts_with("._");
}

[[nodiscard]] std::string to_lower_ascii(std::string_view sv) {
    std::string out{sv};
    for (char &ch : out) {
        if (ch >= 'A' && ch <= 'Z') {
            ch = static_cast<char>(ch - 'A' + 'a');
        }
    }
    return out;
}

[[nodiscard]] Mat4f mat4d_to_core_mat4f(const pxr::GfMatrix4d &gf) noexcept {
    // pxr::GfMatrix4d stores row-vector matrices (`v_row * M`), so row `c` of `gf`
    // is column `c` of column-major `Mat4f`.
    Mat4f m{};
    for (int col = 0; col < 4; ++col) {
        for (int row = 0; row < 4; ++row) {
            m.elements[static_cast<std::size_t>(col * 4 + row)] =
                static_cast<float>(gf[col][row]);
        }
    }
    return m;
}

[[nodiscard]] Vec3f transform_point_mat4(
    const Mat4f &m,
    const Vec3f &p) noexcept {
    return {
        m.elements[0u] * p.x + m.elements[4u] * p.y + m.elements[8u] * p.z +
            m.elements[12u],
        m.elements[1u] * p.x + m.elements[5u] * p.y + m.elements[9u] * p.z +
            m.elements[13u],
        m.elements[2u] * p.x + m.elements[6u] * p.y + m.elements[10u] * p.z +
            m.elements[14u]};
}

[[nodiscard]] float mat3_determinant_mat4(const Mat4f &m) noexcept {
    const float a00 = m.elements[0u], a01 = m.elements[4u], a02 = m.elements[8u];
    const float a10 = m.elements[1u], a11 = m.elements[5u], a12 = m.elements[9u];
    const float a20 = m.elements[2u], a21 = m.elements[6u], a22 = m.elements[10u];
    const float c00 = a11 * a22 - a12 * a21;
    const float c01 = -(a10 * a22 - a12 * a20);
    const float c02 = a10 * a21 - a11 * a20;
    return a00 * c00 + a01 * c01 + a02 * c02;
}

[[nodiscard]] std::array<float, 9u> normal_matrix_3x3(const Mat4f &m) noexcept {
    const float a00 = m.elements[0u], a01 = m.elements[4u], a02 = m.elements[8u];
    const float a10 = m.elements[1u], a11 = m.elements[5u], a12 = m.elements[9u];
    const float a20 = m.elements[2u], a21 = m.elements[6u], a22 = m.elements[10u];

    const float c00 = a11 * a22 - a12 * a21;
    const float c01 = -(a10 * a22 - a12 * a20);
    const float c02 = a10 * a21 - a11 * a20;
    const float c10 = -(a01 * a22 - a02 * a21);
    const float c11 = a00 * a22 - a02 * a20;
    const float c12 = -(a00 * a21 - a01 * a20);
    const float c20 = a01 * a12 - a02 * a11;
    const float c21 = -(a00 * a12 - a02 * a10);
    const float c22 = a00 * a11 - a01 * a10;

    const float det = a00 * c00 + a01 * c01 + a02 * c02;
    if (std::abs(det) <= 1.0e-18f) {
        return {1.0f, 0.0f, 0.0f,
                0.0f, 1.0f, 0.0f,
                0.0f, 0.0f, 1.0f};
    }
    const float inv_det = 1.0f / det;
    // Transpose of cofactor matrix / det is (M^{-1})^T, stored column-major?
    // Actually rows of cofactor/det = columns of M^{-T}, so multiply directly as:
    return {
        c00 * inv_det, c01 * inv_det, c02 * inv_det,
        c10 * inv_det, c11 * inv_det, c12 * inv_det,
        c20 * inv_det, c21 * inv_det, c22 * inv_det};
}

[[nodiscard]] Vec3f transform_normal_3x3(
    const std::array<float, 9u> &nmat,
    const Vec3f &n) noexcept {
    const float x = nmat[0u] * n.x + nmat[1u] * n.y + nmat[2u] * n.z;
    const float y = nmat[3u] * n.x + nmat[4u] * n.y + nmat[5u] * n.z;
    const float z = nmat[6u] * n.x + nmat[7u] * n.y + nmat[8u] * n.z;
    const float len2 = x * x + y * y + z * z;
    if (len2 <= 1.0e-20f) {
        return {0.0f, 0.0f, 1.0f};
    }
    const float inv = 1.0f / std::sqrt(len2);
    return {x * inv, y * inv, z * inv};
}

[[nodiscard]] Vec3f compute_flat_tri_normal(
    const Vec3f &p0,
    const Vec3f &p1,
    const Vec3f &p2) noexcept {
    const Vec3f e1{p1.x - p0.x, p1.y - p0.y, p1.z - p0.z};
    const Vec3f e2{p2.x - p0.x, p2.y - p0.y, p2.z - p0.z};
    const Vec3f cr{
        e1.y * e2.z - e1.z * e2.y,
        e1.z * e2.x - e1.x * e2.z,
        e1.x * e2.y - e1.y * e2.x};
    const float len = std::sqrt(cr.x * cr.x + cr.y * cr.y + cr.z * cr.z);
    if (len <= 1.0e-12f || !std::isfinite(len)) {
        return {0.0f, 0.0f, 1.0f};
    }
    return {cr.x / len, cr.y / len, cr.z / len};
}

// Only unbound Gprims consume these display primvars. When one source in
// a merge has a color layer the destination needs one value per corner,
// including earlier faces that do not read it.
constexpr const char *display_layer = "displayColor";
constexpr Vec4f default_display{0.5f, 0.5f, 0.5f, 1.f};

void append_corner_layers(TriangleMeshDesc &dst, const TriangleMeshDesc &src, bool flip = false) {
    // st is populated from the primary UV buffer on finalization. Other
    // charts must stay parallel to the corners even across material groups.
    const auto start = dst.triangles.size() * 3u;
    const auto end = start + src.triangles.size() * 3u;
    for (auto &[name, attr] : dst.uv_layers) {
        if (name != "st" && !src.uv_layers.contains(name)) attr.values.resize(end);
    }
    for (const auto &[name, attr] : src.uv_layers) {
        if (name == "st") continue;
        auto &target = dst.uv_layers[name];
        target.domain = MeshAttributeDomain::corner;
        auto &v = target.values;
        v.resize(start);
        v.insert(v.end(), attr.values.begin(), attr.values.end());
        if (flip) {
            for (auto i = start; i < end; i += 3u) std::swap(v[i+1u], v[i+2u]);
        }
    }

    const auto it = src.color_attributes.find(display_layer);
    if (it == src.color_attributes.end() && !dst.color_attributes.contains(display_layer)) return;
    auto &layer = dst.color_attributes[display_layer];
    layer.domain = MeshAttributeDomain::corner;
    auto &out = layer.values;
    const auto first = dst.triangles.size() * 3u;
    out.resize(first, default_display);
    if (it == src.color_attributes.end()) {
        out.resize(first + src.triangles.size() * 3u, default_display);
        return;
    }
    const auto &values = it->second.values;
    out.insert(out.end(), values.begin(), values.end());
    if (flip) {
        for (auto i = first; i < out.size(); i += 3u) std::swap(out[i+1u], out[i+2u]);
    }
}

void append_transformed_mesh(
    const contract::TriangleMeshDesc &src,
    const Mat4f &xf,
    contract::TriangleMeshDesc &dst,
    std::map<contract::MaterialId, std::uint32_t> &slot_lookup,
    Vec3f *bbox_min = nullptr,
    Vec3f *bbox_max = nullptr) {
    const std::size_t src_tris = src.triangles.size();
    if (src_tris == 0u || src.positions.empty()) {
        return;
    }
    const std::size_t prev_tris = dst.triangles.size();
    const std::uint32_t v_off = static_cast<std::uint32_t>(dst.positions.size());

    dst.positions.reserve(dst.positions.size() + src.positions.size());
    for (const auto &p : src.positions) {
        const Vec3f tp = transform_point_mat4(xf, p);
        if (bbox_min != nullptr) {
            bbox_min->x = std::min(bbox_min->x, tp.x);
            bbox_min->y = std::min(bbox_min->y, tp.y);
            bbox_min->z = std::min(bbox_min->z, tp.z);
        }
        if (bbox_max != nullptr) {
            bbox_max->x = std::max(bbox_max->x, tp.x);
            bbox_max->y = std::max(bbox_max->y, tp.y);
            bbox_max->z = std::max(bbox_max->z, tp.z);
        }
        dst.positions.push_back(tp);
    }

    const bool flip = mat3_determinant_mat4(xf) < 0.0f;
    append_corner_layers(dst, src, flip);
    const std::array<float, 9u> nmat = normal_matrix_3x3(xf);

    std::vector<std::uint32_t> local_slot_map;
    if (!src.material_slots.empty()) {
        if (prev_tris > 0u && dst.triangle_material_slots.empty()) {
            dst.triangle_material_slots.assign(prev_tris, 0u);
        }
        local_slot_map.resize(src.material_slots.size(), 0u);
        for (std::size_t s = 0u; s < src.material_slots.size(); ++s) {
            auto [sit, sinserted] = slot_lookup.emplace(
                src.material_slots[s],
                static_cast<std::uint32_t>(dst.material_slots.size()));
            if (sinserted) {
                dst.material_slots.push_back(src.material_slots[s]);
            }
            local_slot_map[s] = sit->second;
        }
    }
    const bool emit_slots = !dst.triangle_material_slots.empty() || !src.material_slots.empty();
    if (emit_slots && prev_tris > 0u && dst.triangle_material_slots.empty()) {
        dst.triangle_material_slots.assign(prev_tris, 0u);
    }

    const bool src_normals_corner = (src.normals.values.size() == src_tris * 3u);
    const bool src_normals_vertex =
        !src_normals_corner && (src.normals.values.size() == src.positions.size());
    const bool src_has_normals = src_normals_corner || src_normals_vertex;
    if (src_has_normals && dst.normals.values.empty()) {
        dst.normals.domain = contract::MeshAttributeDomain::corner;
        if (prev_tris > 0u) {
            dst.normals.values.reserve(prev_tris * 3u + src_tris * 3u);
            for (std::size_t pt = 0u; pt < prev_tris; ++pt) {
                const auto &dtri = dst.triangles[pt];
                const Vec3f fn = compute_flat_tri_normal(
                    dst.positions[dtri[0]],
                    dst.positions[dtri[1]],
                    dst.positions[dtri[2]]);
                dst.normals.values.push_back(fn);
                dst.normals.values.push_back(fn);
                dst.normals.values.push_back(fn);
            }
        }
    }
    const bool emit_normals = !dst.normals.values.empty() || src_has_normals;
    if (emit_normals) {
        dst.normals.domain = contract::MeshAttributeDomain::corner;
        dst.normals.values.reserve(dst.normals.values.size() + src_tris * 3u);
    }

    const bool src_has_uv = (src.uv.values.size() == src_tris * 3u);
    if (src_has_uv && dst.uv.values.empty()) {
        dst.uv.domain = contract::MeshAttributeDomain::corner;
        dst.default_uv_available = true;
        if (prev_tris > 0u) {
            dst.uv.values.assign(prev_tris * 3u, Vec2f{0.0f, 0.0f});
        }
    }
    const bool emit_uv = !dst.uv.values.empty() || src_has_uv;
    if (emit_uv) {
        dst.uv.domain = contract::MeshAttributeDomain::corner;
        dst.default_uv_available = true;
        dst.uv.values.reserve(dst.uv.values.size() + src_tris * 3u);
    }

    const bool src_has_ptex_uv = (src.ptex_uv.values.size() == src_tris * 3u);
    if (src_has_ptex_uv && dst.ptex_uv.values.empty()) {
        dst.ptex_uv.domain = contract::MeshAttributeDomain::corner;
        if (prev_tris > 0u) {
            dst.ptex_uv.values.assign(prev_tris * 3u, Vec2f{0.0f, 0.0f});
        }
    }
    const bool emit_ptex_uv = !dst.ptex_uv.values.empty() || src_has_ptex_uv;
    if (emit_ptex_uv) {
        dst.ptex_uv.domain = contract::MeshAttributeDomain::corner;
        dst.ptex_uv.values.reserve(dst.ptex_uv.values.size() + src_tris * 3u);
    }

    const bool src_has_ptex_id = (src.triangle_ptex_face_id.size() == src_tris);
    const bool src_has_ptex_data = (src.triangle_ptex_face_data.size() == src_tris);
    if ((src_has_ptex_id || src_has_ptex_data) && dst.triangle_ptex_face_id.empty() && prev_tris > 0u) {
        dst.triangle_ptex_face_id.assign(prev_tris, 0u);
    }
    if ((src_has_ptex_id || src_has_ptex_data) && dst.triangle_ptex_face_data.empty() && prev_tris > 0u) {
        dst.triangle_ptex_face_data.assign(prev_tris, 0u);
    }
    const bool emit_ptex_meta =
        !dst.triangle_ptex_face_id.empty() || !dst.triangle_ptex_face_data.empty() ||
        src_has_ptex_id || src_has_ptex_data;
    if (emit_ptex_meta) {
        dst.triangle_ptex_face_id.reserve(dst.triangle_ptex_face_id.size() + src_tris);
        dst.triangle_ptex_face_data.reserve(dst.triangle_ptex_face_data.size() + src_tris);
    }

    const bool src_has_smooth = (src.triangle_smooth.size() == src_tris);
    if (src_has_smooth && dst.triangle_smooth.empty() && prev_tris > 0u) {
        dst.triangle_smooth.assign(prev_tris, 0u);
    }
    const bool emit_smooth = !dst.triangle_smooth.empty() || src_has_smooth;
    if (emit_smooth) {
        dst.triangle_smooth.reserve(dst.triangle_smooth.size() + src_tris);
    }

    dst.triangles.reserve(prev_tris + src_tris);
    if (emit_slots) {
        dst.triangle_material_slots.reserve(dst.triangle_material_slots.size() + src_tris);
    }

    for (std::size_t ti = 0u; ti < src_tris; ++ti) {
        const auto &tri = src.triangles[ti];
        const std::uint32_t i0 = tri[0];
        const std::uint32_t i1 = flip ? tri[2] : tri[1];
        const std::uint32_t i2 = flip ? tri[1] : tri[2];
        dst.triangles.push_back({v_off + i0, v_off + i1, v_off + i2});

        const std::size_t c0 = ti * 3u;
        const std::size_t c1 = ti * 3u + (flip ? 2u : 1u);
        const std::size_t c2 = ti * 3u + (flip ? 1u : 2u);

        if (emit_slots) {
            const std::uint32_t raw_slot =
                (src.triangle_material_slots.size() == src_tris)
                    ? src.triangle_material_slots[ti]
                    : 0u;
            dst.triangle_material_slots.push_back(
                raw_slot < local_slot_map.size() ? local_slot_map[raw_slot] : 0u);
        }
        if (emit_smooth) {
            dst.triangle_smooth.push_back(
                src_has_smooth ? src.triangle_smooth[ti] : 0u);
        }
        if (emit_ptex_meta) {
            dst.triangle_ptex_face_id.push_back(
                src_has_ptex_id ? src.triangle_ptex_face_id[ti] : 0u);
            dst.triangle_ptex_face_data.push_back(
                src_has_ptex_data ? src.triangle_ptex_face_data[ti] : 0u);
        }
        if (emit_ptex_uv) {
            if (src_has_ptex_uv) {
                dst.ptex_uv.values.push_back(src.ptex_uv.values[c0]);
                dst.ptex_uv.values.push_back(src.ptex_uv.values[c1]);
                dst.ptex_uv.values.push_back(src.ptex_uv.values[c2]);
            } else {
                dst.ptex_uv.values.push_back(Vec2f{0.0f, 0.0f});
                dst.ptex_uv.values.push_back(Vec2f{0.0f, 0.0f});
                dst.ptex_uv.values.push_back(Vec2f{0.0f, 0.0f});
            }
        }
        if (emit_uv) {
            if (src_has_uv) {
                dst.uv.values.push_back(src.uv.values[c0]);
                dst.uv.values.push_back(src.uv.values[c1]);
                dst.uv.values.push_back(src.uv.values[c2]);
            } else {
                dst.uv.values.push_back(Vec2f{0.0f, 0.0f});
                dst.uv.values.push_back(Vec2f{0.0f, 0.0f});
                dst.uv.values.push_back(Vec2f{0.0f, 0.0f});
            }
        }
        if (emit_normals) {
            if (src_normals_corner) {
                dst.normals.values.push_back(transform_normal_3x3(nmat, src.normals.values[c0]));
                dst.normals.values.push_back(transform_normal_3x3(nmat, src.normals.values[c1]));
                dst.normals.values.push_back(transform_normal_3x3(nmat, src.normals.values[c2]));
            } else if (src_normals_vertex) {
                dst.normals.values.push_back(transform_normal_3x3(nmat, src.normals.values[i0]));
                dst.normals.values.push_back(transform_normal_3x3(nmat, src.normals.values[i1]));
                dst.normals.values.push_back(transform_normal_3x3(nmat, src.normals.values[i2]));
            } else {
                const Vec3f fn = compute_flat_tri_normal(
                    dst.positions[v_off + i0],
                    dst.positions[v_off + i1],
                    dst.positions[v_off + i2]);
                dst.normals.values.push_back(fn);
                dst.normals.values.push_back(fn);
                dst.normals.values.push_back(fn);
            }
        }
    }
}

[[nodiscard]] Vec3f extract_euler_xyz_from_mat4(const Mat4f &m) noexcept {
    // Decompose column-major 3x3 R = Rz(z) * Ry(y) * Rx(x).
    const float r00 = m.elements[0u];
    const float r10 = m.elements[1u];
    const float r20 = m.elements[2u];
    const float r21 = m.elements[6u];
    const float r22 = m.elements[10u];
    const float r01 = m.elements[4u];
    const float r11 = m.elements[5u];

    const float sy = std::clamp(-r20, -1.0f, 1.0f);
    const float ry = std::asin(sy);
    if (std::abs(std::cos(ry)) > 1.0e-5f) {
        const float rx = std::atan2(r21, r22);
        const float rz = std::atan2(r10, r00);
        return {rx, ry, rz};
    }
    // At either pole choose z = 0. The remaining sine term is sy * sin(x).
    const float rx = std::atan2(sy * r01, r11);
    return {rx, ry, 0.0f};
}

// Immutable and shared by material workers. A numeric time must also drive
// static children of animated ancestors, indexed primvars, masks and bounds.
struct UsdSample {
    std::optional<double> time_code;

    [[nodiscard]] pxr::UsdTimeCode time() const {
        return time_code ? pxr::UsdTimeCode(*time_code) : pxr::UsdTimeCode::Default();
    }

    [[nodiscard]] pxr::UsdTimeCode time_for(
        const pxr::UsdAttribute &attr) const {
        if (time_code) return time();
        if (!attr || !attr.IsValid()) {
            return pxr::UsdTimeCode::Default();
        }
        const auto info = attr.GetResolveInfo(pxr::UsdTimeCode::Default());
        if (info.GetSource() == pxr::UsdResolveInfoSourceDefault) {
            return pxr::UsdTimeCode::Default();
        }
        if (attr.GetNumTimeSamples() > 0u) {
            std::vector<double> times;
            if (attr.GetTimeSamples(&times) && !times.empty()) {
                return pxr::UsdTimeCode(times.front());
            }
        }
        return pxr::UsdTimeCode::Default();
    }

    template <typename T>
    bool attribute(
        const pxr::UsdAttribute &attr,
        T *out) const {
        if (time_code) return attr && out && attr.Get(out, time());
        if (!attr || !attr.IsValid() || out == nullptr) {
            return false;
        }
        const auto info = attr.GetResolveInfo(pxr::UsdTimeCode::Default());
        if (info.GetSource() == pxr::UsdResolveInfoSourceDefault) {
            if (attr.Get(out, pxr::UsdTimeCode::Default())) {
                return true;
            }
        }
        if (attr.GetNumTimeSamples() > 0u) {
            std::vector<double> times;
            if (attr.GetTimeSamples(&times) && !times.empty()) {
                if (attr.Get(out, pxr::UsdTimeCode(times.front()))) {
                    return true;
                }
            }
        }
        return attr.Get(out, pxr::UsdTimeCode::Default());
    }

    template <typename T>
    bool primvar(
        const pxr::UsdGeomPrimvar &pv,
        T *out,
        bool flatten = false) const {
        (void)flatten;
        if (!pv || !pv.IsDefined() || out == nullptr) {
            return false;
        }
        const pxr::UsdTimeCode tc = time_for(pv.GetAttr());
        if (pv.Get(out, tc)) {
            return true;
        }
        if (!time_code && tc != pxr::UsdTimeCode::Default()) {
            return pv.Get(out, pxr::UsdTimeCode::Default());
        }
        return false;
    }

    template <typename T>
    bool flattened(
        const pxr::UsdGeomPrimvar &pv,
        pxr::VtArray<T> *out) const {
        if (!pv || !pv.IsDefined() || out == nullptr) {
            return false;
        }
        const pxr::UsdTimeCode tc = time_for(pv.GetAttr());
        if (pv.ComputeFlattened(out, tc)) {
            return true;
        }
        if (!time_code && tc != pxr::UsdTimeCode::Default()) {
            return pv.ComputeFlattened(out, pxr::UsdTimeCode::Default());
        }
        return false;
    }

    [[nodiscard]] pxr::UsdTimeCode instancer_time(
        const pxr::UsdGeomPointInstancer &pi) const {
        if (time_code) return time();
        const pxr::UsdAttribute attrs[] = {
            pi.GetProtoIndicesAttr(),
            pi.GetPositionsAttr(),
            pi.GetOrientationsAttr(),
            pi.GetScalesAttr(),
            pi.GetIdsAttr(),
            pi.GetInvisibleIdsAttr()};
        bool has_ts = false;
        double min_t = 0.0;
        for (const auto &attr : attrs) {
            if (!attr || !attr.IsValid()) {
                continue;
            }
            const auto info = attr.GetResolveInfo(pxr::UsdTimeCode::Default());
            if (info.GetSource() != pxr::UsdResolveInfoSourceDefault &&
                attr.GetNumTimeSamples() > 0u) {
                std::vector<double> times;
                if (attr.GetTimeSamples(&times) && !times.empty()) {
                    if (!has_ts || times.front() < min_t) {
                        min_t = times.front();
                        has_ts = true;
                    }
                }
            }
        }
        return has_ts ? pxr::UsdTimeCode(min_t) : pxr::UsdTimeCode::Default();
    }

    [[nodiscard]] pxr::GfMatrix4d world(
        pxr::UsdGeomXformCache &cache,
        const pxr::UsdPrim &prim) const {
        if (time_code) return cache.GetLocalToWorldTransform(prim);
        const pxr::UsdGeomXformable xformable(prim);
        if (!xformable || !xformable.TransformMightBeTimeVarying()) {
            return cache.GetLocalToWorldTransform(prim);
        }
        bool needs_ts = false;
        double min_t = 0.0;
        for (pxr::UsdPrim cur = prim; cur && !cur.IsPseudoRoot(); cur = cur.GetParent()) {
            const pxr::UsdGeomXformable cx(cur);
            if (!cx) {
                continue;
            }
            bool resets = false;
            for (const auto &op : cx.GetOrderedXformOps(&resets)) {
                const auto attr = op.GetAttr();
                if (!attr) {
                    continue;
                }
                const auto info = attr.GetResolveInfo(pxr::UsdTimeCode::Default());
                if (info.GetSource() != pxr::UsdResolveInfoSourceDefault &&
                    attr.GetNumTimeSamples() > 0u) {
                    std::vector<double> times;
                    if (attr.GetTimeSamples(&times) && !times.empty()) {
                        if (!needs_ts || times.front() < min_t) {
                            min_t = times.front();
                            needs_ts = true;
                        }
                    }
                }
            }
        }
        if (!needs_ts) {
            return cache.GetLocalToWorldTransform(prim);
        }
        pxr::UsdGeomXformCache ts_cache{pxr::UsdTimeCode(min_t)};
        return ts_cache.GetLocalToWorldTransform(prim);
    }
};

struct MeshUV {
    pxr::VtArray<pxr::GfVec2f> values;
    pxr::VtArray<int> indices;
    pxr::VtArray<int> face_varying_indices;
    pxr::TfToken interpolation{pxr::UsdGeomTokens->faceVarying};
};

[[nodiscard]] MeshUV read_mesh_uv(const UsdSample &sample,
                                  const pxr::UsdGeomPrimvar &pv,
                                  bool adaptive) {
    MeshUV uv;
    if (!pv || !pv.HasValue()) return uv;
    uv.interpolation = pv.GetInterpolation();
    if (sample.flattened(pv, &uv.values) && !uv.values.empty()) {
        // Flattening discards seam identity needed by OpenSubdiv.
        if (adaptive && uv.interpolation == pxr::UsdGeomTokens->faceVarying && pv.IsIndexed()) {
            pv.GetIndices(&uv.face_varying_indices, sample.time_for(pv.GetIndicesAttr()));
        }
    } else if (sample.primvar(pv, &uv.values) && !uv.values.empty()) {
        const auto attr = pv.GetIndicesAttr();
        pv.GetIndices(&uv.indices, sample.time_for(attr ? attr : pv.GetAttr()));
    }
    return uv;
}

[[nodiscard]] std::vector<Vec2f> expand_mesh_uv(const MeshUV &uv, std::size_t point_count,
                                                std::span<const int> counts,
                                                std::span<const int> corners) {
    if (uv.values.empty()) return {};
    const auto &mode = uv.interpolation;
    const bool point = mode == pxr::UsdGeomTokens->vertex || mode == pxr::UsdGeomTokens->varying;
    const bool face = mode == pxr::UsdGeomTokens->uniform;
    const bool constant = mode == pxr::UsdGeomTokens->constant;
    const auto expected = point ? point_count : face ? counts.size() : constant ? 1u : corners.size();
    if ((uv.indices.empty() ? uv.values.size() : uv.indices.size()) != expected) return {};
    std::vector<Vec2f> result;
    result.reserve(corners.size());
    for (std::size_t f = 0; f < counts.size(); ++f) {
        for (int k = 0; k < counts[f]; ++k) {
            const auto c = result.size();
            if (c >= corners.size()) return {};
            auto j = point ? static_cast<std::size_t>(corners[c]) : face ? f : constant ? 0u : c;
            if (j >= expected) return {};
            if (!uv.indices.empty()) j = static_cast<std::size_t>(uv.indices[j]);
            if (j >= uv.values.size()) return {};
            result.push_back({uv.values[j][0], uv.values[j][1]});
        }
    }
    if (result.size() != corners.size()) return {};
    return result;
}

// Resolve the same implicit UV set for the pre-subdivision sharing key and
// the emitted mesh. An unqualified UV lookup can use a unique texCoord2f
// array even if the DCC didn't name it "st". Never pick arbitrary float2
// data or depend on primvar enumeration order when several sets coexist.
[[nodiscard]] MeshUV read_default_mesh_uv(const UsdSample &sample,
                                          const pxr::UsdGeomPrimvarsAPI &api,
                                          bool adaptive) {
    for (const char *name : {"st", "uv", "UVMap"}) {
        auto uv = read_mesh_uv(sample, api.GetPrimvar(pxr::TfToken(name)), adaptive);
        if (!uv.values.empty()) return uv;
    }
    pxr::UsdGeomPrimvar only;
    for (const auto &pv : api.GetPrimvars()) {
        if (pv.GetTypeName() != pxr::SdfValueTypeNames->TexCoord2fArray ||
            !pv.HasAuthoredValue()) continue;
        const auto interp = pv.GetInterpolation();
        if (interp != pxr::UsdGeomTokens->vertex && interp != pxr::UsdGeomTokens->varying &&
            interp != pxr::UsdGeomTokens->faceVarying) continue;
        if (only) return {};
        only = pv;
    }
    return read_mesh_uv(sample, only, adaptive);
}

// Geometry purpose is independent of the material binding purpose. Let
// OpenUSD resolve inherited opinions on the composed prim, including inside
// native instances. A child can override purpose, unlike invisible visibility.
class RenderPurposes {
    pxr::TfTokenVector _included;
public:
    explicit RenderPurposes(const pxr::UsdStageRefPtr &stage) {
        const auto settings = pxr::UsdRenderSettings::GetStageRenderSettings(stage);
        pxr::VtArray<pxr::TfToken> values;
        if (settings && settings.GetIncludedPurposesAttr().Get(&values)) {
            _included.assign(values.begin(), values.end());
        } else {
            _included = {pxr::UsdGeomTokens->default_, pxr::UsdGeomTokens->render};
        }
    }
    [[nodiscard]] const auto &tokens() const noexcept { return _included; }

    [[nodiscard]] bool includes(const pxr::UsdPrim &prim) const {
        if (!prim.IsA<pxr::UsdGeomBoundable>()) return true;
        const auto value = pxr::UsdGeomImageable(prim).ComputePurpose();
        return std::find(_included.begin(), _included.end(), value) != _included.end();
    }

    template<typename Iterator>
    [[nodiscard]] bool accepts(Iterator &it) const {
        const auto &prim = *it;
        if (includes(prim)) return true;
        // A skipped instancer still owns its prototype namespace. Do not
        // emit its template meshes as stand-alone placements.
        if (prim.template IsA<pxr::UsdGeomPointInstancer>()) it.PruneChildren();
        return false;
    }
};

// Resolve the topology before reading any varying channels. The manifest
// and the emitted geometry must agree on the number of valid strands.
[[nodiscard]] std::optional<basis_curves::Layout> read_curve_layout(
    const UsdSample &sample, const pxr::UsdGeomCurves &curves,
    const pxr::VtArray<int> &counts, std::size_t points) {
    const auto prim = curves.GetPrim();
    if (prim.IsA<pxr::UsdGeomNurbsCurves>()) {
        return basis_curves::Layout{contract::CurveBasis::bspline_spans, 0u};
    }
    const pxr::UsdGeomBasisCurves source{prim};
    pxr::TfToken kind, basis, wrap;
    if (!source || !sample.attribute(source.GetTypeAttr(), &kind) ||
        (kind != pxr::UsdGeomTokens->linear && !sample.attribute(source.GetBasisAttr(), &basis)) ||
        !sample.attribute(source.GetWrapAttr(), &wrap)) { return {}; }
    return basis_curves::layout(kind.GetString(), basis.GetString(), wrap.GetString(), counts, points);
}

// Resolve the same authored widths for inspection, reconciliation and upload.
// A width is a diameter in object space. Never expand a zero tip or a fine
// strand to a fixed scene-unit minimum just to pad the acceleration bounds.
struct CurveWidths {
    pxr::VtArray<float> values;
    pxr::TfToken interpolation;
    bool readable{true};

    [[nodiscard]] bool supported(std::size_t strands, std::size_t points,
                                 std::size_t varying = 0u) const {
        if (!readable) { return false; }
        if (values.empty()) { return true; }
        if (interpolation == pxr::UsdGeomTokens->uniform) { return values.size() == strands; }
        if (interpolation == pxr::UsdGeomTokens->constant) { return values.size() == 1u; }
        if (interpolation == pxr::UsdGeomTokens->varying) { return values.size() == varying; }
        if (interpolation != pxr::UsdGeomTokens->vertex) { return false; }
        // Preserve single-width assets that omit the interpolation metadata.
        return values.size() == points || values.size() == 1u;
    }

    [[nodiscard]] float radius(std::size_t strand, std::size_t point) const {
        if (values.empty()) { return 0.5f; }
        const auto i = interpolation == pxr::UsdGeomTokens->uniform ? strand : point;
        return values[values.size() == 1u ? 0u : i] * 0.5f;
    }
};

[[nodiscard]] CurveWidths read_curve_widths(const UsdSample &sample,
                                            const pxr::UsdGeomCurves &curves) {
    CurveWidths out;
    const auto pv = pxr::UsdGeomPrimvarsAPI{curves.GetPrim()}.FindPrimvarWithInheritance(
        pxr::TfToken{"widths"});
    if (pv && pv.HasValue()) {
        out.interpolation = pv.GetInterpolation();
        out.readable = pv.GetElementSize() == 1 && sample.flattened(pv, &out.values);
    } else {
        out.interpolation = curves.GetWidthsInterpolation();
        sample.attribute(curves.GetWidthsAttr(), &out.values);
    }
    if (out.readable) {
        const auto &values = out.values;
        out.readable = std::all_of(values.begin(), values.end(), [](float diameter) {
            return std::isfinite(diameter) && diameter >= 0.0f;
        });
    }
    return out;
}

// UsdGeomCurves defines oriented widths through normals, including an
// indexed primvars:normals opinion. Expand only the declared domain. A
// constant zero vector is common on exported guides and defines no frame.
using CurveNormals = pxr::VtArray<pxr::GfVec3f>;
[[nodiscard]] bool read_curve_normals(const UsdSample &sample,
    const pxr::UsdGeomCurves &curves, const pxr::VtArray<int> &counts,
    std::size_t points, std::size_t varying, CurveNormals &out, bool &linear,
    std::vector<std::string> &diagnostics) {
    const auto prim = curves.GetPrim();
    const auto pv = pxr::UsdGeomPrimvarsAPI{prim}.FindPrimvarWithInheritance(
        pxr::TfToken{"normals"});
    auto domain = curves.GetNormalsInterpolation();
    CurveNormals values;
    if (pv && pv.HasValue()) {
        domain = pv.GetInterpolation();
        if (pv.GetElementSize() != 1 || !sample.flattened(pv, &values)) { return false; }
    } else if (curves.GetNormalsAttr().HasAuthoredValue()) {
        if (!sample.attribute(curves.GetNormalsAttr(), &values)) { return false; }
    }
    if (values.empty()) { return true; }
    bool nonzero = false;
    for (const auto &n : values) {
        if (!std::isfinite(n[0]) || !std::isfinite(n[1]) || !std::isfinite(n[2])) { return false; }
        nonzero |= n.GetLengthSq() > 0.f;
    }
    if (!nonzero) {
        diagnostics.emplace_back(prim.GetPath().GetString() +
            " all curve normals are zero, using unoriented widths");
        return true;
    }
    if (domain == pxr::UsdGeomTokens->varying && values.size() == varying) {
        out = std::move(values);
        linear = true;
        return true;
    }
    if (domain == pxr::UsdGeomTokens->vertex && values.size() == points) {
        out = std::move(values);
        return true;
    }
    const bool uniform = domain == pxr::UsdGeomTokens->uniform;
    const bool constant = domain == pxr::UsdGeomTokens->constant;
    if ((!uniform && !constant) || values.size() != (uniform ? counts.size() : 1u)) {
        return false;
    }
    out.reserve(points);
    for (std::size_t i = 0; i < counts.size(); ++i) {
        if (counts[i] < 0 || static_cast<std::size_t>(counts[i]) > points - out.size()) { return false; }
        for (int k = 0; k < counts[i]; ++k) { out.push_back(values[uniform ? i : 0u]); }
    }
    return out.size() == points;
}

// Curve UVs use three different cardinalities. Keep the USD domain until
// chunking so skipped strands advance the source cursors exactly once.
struct CurveUvSource {
    enum class Domain { constant, uniform, varying, vertex };
    std::string name;
    Domain domain{};
    pxr::VtArray<pxr::GfVec2f> values;

    void append(contract::CurveGeometryDesc &geom, const basis_curves::Layout &layout,
                std::size_t strand, std::size_t first, std::size_t varying_first,
                std::size_t count) const {
        const auto uv = [&](std::size_t i) {
            return Vec2f{values[i][0], values[i][1]};
        };
        if (domain == Domain::constant || domain == Domain::uniform) {
            geom.uv_layers[name].push_back(uv(domain == Domain::constant ? 0u : strand));
            return;
        }
        auto &layer = geom.key_uv_layers[name];
        if (domain == Domain::vertex) {
            layer.interpolation = contract::CurveKeyUvLayer::Interpolation::basis;
        }
        layout.visit_keys(count, [&](std::size_t j, std::size_t knot) {
            const auto i = domain == Domain::vertex ? first + j : varying_first + knot;
            layer.values.push_back(uv(i));
        });
    }
};

[[nodiscard]] std::vector<CurveUvSource> read_curve_uvs(
    const UsdSample &sample, const pxr::UsdPrim &prim,
    const pxr::VtArray<int> &counts, std::size_t point_count, std::size_t varying,
    const std::optional<UsdCurveUvPair> &pair,
    std::vector<std::string> &diagnostics) {
    std::vector<CurveUvSource> result;
    const auto api = pxr::UsdGeomPrimvarsAPI{prim};
    using Domain = CurveUvSource::Domain;
    const auto domain = [&](const pxr::TfToken &interpolation) -> std::pair<Domain, std::size_t> {
        if (interpolation == pxr::UsdGeomTokens->constant) { return {Domain::constant, 1u}; }
        if (interpolation == pxr::UsdGeomTokens->uniform) { return {Domain::uniform, counts.size()}; }
        if (interpolation == pxr::UsdGeomTokens->vertex) { return {Domain::vertex, point_count}; }
        if (interpolation == pxr::UsdGeomTokens->varying) { return {Domain::varying, varying}; }
        return {Domain::constant, 0u};
    };
    for (const auto &pv : api.FindPrimvarsWithInheritance()) {
        if (!pv || !pv.HasValue()) { continue; }
        const auto type = pv.GetTypeName();
        const auto name = pv.GetPrimvarName().GetString();
        const bool texcoord = type == pxr::SdfValueTypeNames->TexCoord2fArray ||
                              type == pxr::SdfValueTypeNames->TexCoord2f;
        if (!texcoord && name != "st" && name != "uv" && name != "UVMap" &&
            type != pxr::SdfValueTypeNames->Float2Array &&
            type != pxr::SdfValueTypeNames->Float2) { continue; }
        const auto report = [&](std::string message) {
            diagnostics.emplace_back(prim.GetPath().GetString() +
                                     " primvars:" + name + " " + message);
        };
        if (pv.GetElementSize() != 1) {
            report("has unsupported UV elementSize " + std::to_string(pv.GetElementSize()));
            continue;
        }
        const auto interpolation = pv.GetInterpolation();
        const auto [kind, expected] = domain(interpolation);
        CurveUvSource src{.name = name, .domain = kind};
        if (!expected) {
            report("has unsupported UV interpolation or topology " + interpolation.GetString());
            continue;
        }
        if (!type.IsArray() && src.domain == Domain::constant && !pv.IsIndexed()) {
            pxr::GfVec2f value;
            if (sample.primvar(pv, &value)) { src.values.push_back(value); }
        } else if (!sample.flattened(pv, &src.values)) {
            report("could not be read as indexed or unindexed float2 UVs");
            continue;
        }
        if (src.values.size() != expected) {
            // Some writers allocate extra, zero-filled blocks. Only the first
            // contiguous vertex domain is addressable. Never infer a stride,
            // truncate indexed data or accept an undersized layer.
            const auto *data = src.values.cdata();
            const auto size = src.values.size();
            if (src.domain == Domain::vertex && !pv.IsIndexed() && size > expected &&
                size % expected == 0u &&
                std::all_of(data + expected, data + size, [](const auto &v) {
                    return v[0] == 0.0f && v[1] == 0.0f;
                })) {
                report("uses " + std::to_string(expected) + " vertex UVs with " +
                       std::to_string(size - expected) + " extra zero values ignored");
            } else {
                report("has " + std::to_string(size) + " UVs, expected " +
                       std::to_string(expected) + " at " + interpolation.GetString());
                continue;
            }
        }
        result.emplace_back(std::move(src));
    }
    // Scalar attributes need an explicit mapping. A malformed or blocked
    // authored st must not be masked by a seemingly plausible substitute.
    if (!pair || prim.HasAttribute(pxr::TfToken{"primvars:st"}) ||
        api.FindPrimvarWithInheritance(pxr::TfToken{"st"})) {
        return result;
    }
    const auto u = api.FindPrimvarWithInheritance(pxr::TfToken{pair->u});
    const auto v = api.FindPrimvarWithInheritance(pxr::TfToken{pair->v});
    const auto names = "primvars:" + pair->u + " and primvars:" + pair->v;
    const auto report = [&](const std::string &reason) {
        diagnostics.emplace_back(prim.GetPath().GetString() + " " + reason + " " + names);
    };
    if (!u || !v || u.GetInterpolation() != v.GetInterpolation()) {
        report("missing or incompatible curve UV pair");
        return result;
    }
    const auto [kind, expected] = domain(u.GetInterpolation());
    const auto scalar = [&](const pxr::UsdGeomPrimvar &pv, pxr::VtArray<float> &values) {
        if (pv.GetElementSize() != 1) { return false; }
        if (pv.GetTypeName() == pxr::SdfValueTypeNames->Float &&
            kind == Domain::constant && !pv.IsIndexed()) {
            float b{};
            if (!sample.primvar(pv, &b)) { return false; }
            values.push_back(b);
            return true;
        }
        return pv.GetTypeName() == pxr::SdfValueTypeNames->FloatArray &&
               sample.flattened(pv, &values) && values.size() == expected;
    };
    pxr::VtArray<float> us, vs;
    if (!expected || !scalar(u, us) || !scalar(v, vs)) {
        report("invalid curve UV data in");
        return result;
    }
    CurveUvSource src{.name = "st", .domain = kind};
    src.values.reserve(expected);
    for (std::size_t i = 0; i < expected; ++i) {
        if (!std::isfinite(us[i]) || !std::isfinite(vs[i])) {
            report("non-finite curve UV data in");
            return result;
        }
        src.values.push_back(pxr::GfVec2f{us[i], vs[i]});
    }
    result.emplace_back(std::move(src));
    report("mapped missing curve st from");
    return result;
}

// Convert each non-empty cubic polynomial knot span to one equivalent
// cardinal span. The de Boor blossom gives its four Bezier controls using
// only the original knot values. Inverting the uniform B-spline-to-Bezier
// matrix then lets the shared spline kernel trace exactly this span, with
// the original number of intervals even when neighboring knots are uneven.
// Varying homogeneous weights or trimmed ranges need a different evaluator.
[[nodiscard]] bool prepare_cubic_nurbs(
    const pxr::UsdGeomNurbsCurves &nurbs, const UsdSample &sample,
    pxr::VtArray<int> &counts, pxr::VtArray<pxr::GfVec3f> &points,
    CurveWidths &diameters, std::vector<CurveUvSource> *layers, CurveNormals *normals) {
    auto &widths = diameters.values;
    const bool vertex_widths = widths.size() > 1u &&
        diameters.interpolation == pxr::UsdGeomTokens->vertex;
    pxr::VtArray<int> orders;
    pxr::VtArray<double> knots, weights;
    pxr::VtArray<pxr::GfVec2d> ranges;
    if (!sample.attribute(nurbs.GetOrderAttr(), &orders) ||
        !sample.attribute(nurbs.GetKnotsAttr(), &knots)) return false;
    sample.attribute(nurbs.GetRangesAttr(), &ranges);
    sample.attribute(nurbs.GetPointWeightsAttr(), &weights);
    if (orders.size() != counts.size() ||
        (!ranges.empty() && ranges.size() != counts.size()) ||
        (!weights.empty() && weights.size() != points.size()) ||
        !diameters.supported(counts.size(), points.size())) return false;

    std::vector<pxr::VtArray<pxr::GfVec2f>> expanded_uvs(layers ? layers->size() : 0u);
    pxr::VtArray<pxr::GfVec3f> expanded;
    pxr::VtArray<float> expanded_widths;
    CurveNormals expanded_normals;
    pxr::VtArray<int> expanded_counts;
    std::size_t start = 0, base = 0;
    for (std::size_t c = 0; c < counts.size(); ++c) {
        if (orders[c] != 4 || counts[c] < 4) return false;
        const std::size_t n = static_cast<std::size_t>(counts[c]);
        if (n > points.size() - start || n + 4 > knots.size() - base) return false;
        const auto *u = knots.cdata() + base;
        if (!(u[3] < u[n]) || (!ranges.empty() &&
            (ranges[c][0] != u[3] || ranges[c][1] != u[n]))) return false;
        for (std::size_t j = 0; j < n + 4; ++j)
            if (!std::isfinite(u[j]) || (j && u[j] < u[j-1])) return false;
        for (std::size_t j = start; j < start + n; ++j) {
            if (!weights.empty() && (!(weights[j] > 0.) || !std::isfinite(weights[j]) ||
                                     weights[j] != weights[start])) return false;
        }
        const auto offset = expanded.size();
        for (std::size_t k = 0; k + 3 < n; ++k) {
            const double lo = u[k+3], hi = u[k+4];
            if (lo == hi) continue;
            std::array<pxr::GfVec3f, 4> span{};
            std::array<float, 4> span_widths{};
            const auto controls = [&](const auto &value) {
                const auto blossom = [&](int high) {
                    double p[4];
                    for (int j = 0; j < 4; ++j) {
                        p[j] = value(start + k + static_cast<std::size_t>(j));
                    }
                    for (int r = 1; r <= 3; ++r) {
                        const auto t = r <= 3-high ? lo : hi;
                        for (int j = 3; j >= r; --j) {
                            const auto left = u[k + static_cast<std::size_t>(j)], right = u[k + static_cast<std::size_t>(j + 4 - r)];
                            const auto f = (t-left)/(right-left);
                            p[j] = (1.-f)*p[j-1] + f*p[j];
                        }
                    }
                    return p[3];
                };
                const auto a = blossom(0), b = blossom(1), d = blossom(2), e = blossom(3);
                return std::array<double, 4>{6*a-7*b+2*d, 2*b-d, 2*d-b, 6*e-7*d+2*b};
            };
            for (int axis = 0; axis < (vertex_widths ? 4 : 3); ++axis) {
                const auto q = controls([&](std::size_t i) {
                    return axis == 3 ? widths.cdata()[i] : points.cdata()[i][axis];
                });
                for (int j = 0; j < 4; ++j) {
                    const auto value = static_cast<float>(q[j]);
                    if (!std::isfinite(value) || (axis == 3 && value < 0.f)) return false;
                    if (axis == 3) span_widths[j] = value;
                    else span[j][axis] = value;
                }
            }
            if (normals && !normals->empty()) {
                std::array<pxr::GfVec3f, 4> frame{};
                for (int axis = 0; axis < 3; ++axis) {
                    const auto src = controls([&](std::size_t i) { return normals->cdata()[i][axis]; });
                    for (int j = 0; j < 4; ++j) {
                        frame[j][axis] = static_cast<float>(src[j]);
                        if (!std::isfinite(frame[j][axis])) { return false; }
                    }
                }
                for (const auto &n : frame) { expanded_normals.push_back(n); }
            }
            for (std::size_t l = 0; l < expanded_uvs.size(); ++l) {
                const auto &layer = (*layers)[l];
                if (layer.domain != CurveUvSource::Domain::vertex) { continue; }
                const auto a = controls([&](std::size_t i) { return layer.values[i][0]; });
                const auto b = controls([&](std::size_t i) { return layer.values[i][1]; });
                for (std::size_t j = 0; j < 4; ++j) {
                    const auto s = static_cast<float>(a[j]);
                    const auto t = static_cast<float>(b[j]);
                    if (!std::isfinite(s) || !std::isfinite(t)) { return false; }
                    expanded_uvs[l].push_back(pxr::GfVec2f{s, t});
                }
            }
            for (int j = 0; j < 4; ++j) {
                expanded.push_back(span[j]);
                if (vertex_widths) expanded_widths.push_back(span_widths[j]);
            }
        }
        if (expanded.size() == offset || expanded.size()-offset > static_cast<std::size_t>(std::numeric_limits<int>::max())) return false;
        expanded_counts.push_back(static_cast<int>(expanded.size()-offset));
        start += n;
        base += n + 4;
    }
    if (start != points.size() || base != knots.size()) return false;
    for (std::size_t l = 0; l < expanded_uvs.size(); ++l) {
        if (!expanded_uvs[l].empty()) { (*layers)[l].values = std::move(expanded_uvs[l]); }
    }
    points = std::move(expanded);
    if (normals) *normals = std::move(expanded_normals);
    if (vertex_widths) widths = std::move(expanded_widths);
    counts = std::move(expanded_counts);
    return true;
}

[[nodiscard]] bool prepare_curve_controls(
    const pxr::UsdGeomCurves &curves, const UsdSample &sample,
    pxr::VtArray<int> &counts, pxr::VtArray<pxr::GfVec3f> &points, CurveWidths &widths,
    const basis_curves::Layout &layout, std::vector<CurveUvSource> *layers = nullptr,
    CurveNormals *normals = nullptr) {
    if (counts.empty() || points.empty() ||
        !widths.supported(counts.size(), points.size(), layout.varying)) {
        return false;
    }
    if (layout.basis == contract::CurveBasis::bspline_spans) {
        const pxr::UsdGeomNurbsCurves nurbs{curves.GetPrim()};
        return prepare_cubic_nurbs(nurbs, sample, counts, points, widths, layers, normals);
    }
    return true;
}

[[nodiscard]] contract::CameraModelDesc authored_camera_model(
    const UsdSample &sample, const pxr::UsdPrim &prim,
    contract::CameraProjection projection, float focal, float film_radius,
    std::vector<std::string> &diagnostics) {
    const auto unsupported = [&](const std::string &why) {
        diagnostics.push_back(prim.GetPath().GetString() +
                              " uses the standard camera because " + why);
        return contract::CameraModelDesc{};
    };
    const auto get = [&](const char *name, auto &v) {
        const auto attr = prim.GetAttribute(pxr::TfToken(name));
        return !attr || !attr.HasAuthoredValueOpinion() || sample.attribute(attr, &v);
    };
    bool enabled = false;
    if (!get("al_distort_enabled", enabled)) return unsupported("al_distort_enabled is invalid");
    if (!enabled) return {};
    pxr::TfToken model;
    if (!get("al_distort_model", model) ||
        model != pxr::TfToken("AL_3DE_Classic_LD_Model")) {
        return unsupported("the authored distortion model is unsupported: " + model.GetString());
    }
    if (projection != contract::CameraProjection::perspective ||
        !(film_radius > 0.f && focal > 0.f)) {
        return unsupported("Classic 3DE requires a perspective gate with a positive focal length");
    }
    bool automatic = false, pin = false;
    float cx = 0.f, cy = 0.f, breathing = 1.f;
    if (!get("al_distort_auto", automatic) || !get("al_distort_pin_edges", pin) ||
        !get("al_distort_center_x", cx) || !get("al_distort_center_y", cy) ||
        !get("al_distort_lens_breathing_multiply", breathing) ||
        automatic || pin || cx != 0.f || cy != 0.f || breathing != 1.f) {
        return unsupported("automatic distortion, pinned edges, shifted centers or breathing are unsupported");
    }
    contract::Classic3DECoefficients c{.focal_over_radius = focal / film_radius};
    if (!get("al_distort_distortion", c.distortion) ||
        !get("al_distort_anamorphic_squeeze", c.anamorphic_squeeze) ||
        !get("al_distort_curvature_x", c.curvature_x) ||
        !get("al_distort_curvature_y", c.curvature_y) ||
        !get("al_distort_quartic_distortion", c.quartic) ||
        !(c.anamorphic_squeeze > 0.f && c.focal_over_radius > 0.f) ||
        !std::isfinite(c.anamorphic_squeeze) || !std::isfinite(1.f / c.anamorphic_squeeze) ||
        !std::isfinite(c.distortion) || !std::isfinite(c.quartic) ||
        !std::isfinite(c.curvature_x) || !std::isfinite(c.curvature_y) ||
        !std::isfinite(c.focal_over_radius)) {
        return unsupported("Classic 3DE calibration data is invalid");
    }
    return {.kind = contract::CameraModelKind::classic_3de, .classic_3de = c};
}

void apply_usd_lux_color_temperature(
    const UsdSample &sample,
    const pxr::UsdPrim &prim,
    const pxr::UsdLuxLightAPI &lapi,
    pxr::GfVec3f &col) {
    static const pxr::TfToken kBareEnableCt("enableColorTemperature");
    static const pxr::TfToken kBareCt("colorTemperature");
    bool enable_ct = false;
    const auto api_en = lapi.GetEnableColorTemperatureAttr();
    const auto bare_en = prim.GetAttribute(kBareEnableCt);
    if (api_en && api_en.HasAuthoredValue()) {
        sample.attribute(api_en, &enable_ct);
    } else if (bare_en && bare_en.HasAuthoredValue()) {
        sample.attribute(bare_en, &enable_ct);
    }
    if (!enable_ct) {
        return;
    }
    float ct = 6500.0f;
    const auto api_ct = lapi.GetColorTemperatureAttr();
    const auto bare_ct = prim.GetAttribute(kBareCt);
    if (api_ct && api_ct.HasAuthoredValue()) {
        sample.attribute(api_ct, &ct);
    } else if (bare_ct && bare_ct.HasAuthoredValue()) {
        sample.attribute(bare_ct, &ct);
    }
    const pxr::GfVec3f bb =
        pxr::UsdLuxBlackbodyTemperatureAsRgb(std::clamp(ct, 1000.0f, 10000.0f));
    col[0] *= bb[0];
    col[1] *= bb[1];
    col[2] *= bb[2];
}

[[nodiscard]] bool read_shaping_cone(
    const UsdSample &sample,
    const pxr::UsdPrim &prim,
    float &half_angle_deg,
    float &softness) {
    static const pxr::TfToken kBareAngle("shaping:cone:angle");
    static const pxr::TfToken kBareSoftness("shaping:cone:softness");
    const pxr::UsdLuxShapingAPI shaping(prim);
    half_angle_deg = 90.0f;
    const auto api_angle = shaping.GetShapingConeAngleAttr();
    const auto bare_angle = prim.GetAttribute(kBareAngle);
    bool authored = false;
    if (api_angle && api_angle.HasAuthoredValue()) {
        authored = sample.attribute(api_angle, &half_angle_deg);
    } else if (bare_angle && bare_angle.HasAuthoredValue()) {
        authored = sample.attribute(bare_angle, &half_angle_deg);
    }
    softness = 0.0f;
    const auto api_soft = shaping.GetShapingConeSoftnessAttr();
    const auto bare_soft = prim.GetAttribute(kBareSoftness);
    if (api_soft && api_soft.HasAuthoredValue()) {
        sample.attribute(api_soft, &softness);
    } else if (bare_soft && bare_soft.HasAuthoredValue()) {
        sample.attribute(bare_soft, &softness);
    }
    return authored;
}

// Optical prescription assets use the four-column PBRT convention in millimeters.
// The camera gate is authored in tenths of a USD stage unit. The stop diameter
// is a physical iris, distinct from an entrance pupil or the nominal f-number.
[[nodiscard]] bool set_compound_lens(
    const UsdSample &sample, const pxr::UsdPrim &prim, const UsdStageSpace &space,
    float gate_width, float gate_height, float focus, contract::CameraDesc &camera,
    std::vector<std::string> &diagnostics) {
    const auto file = prim.GetAttribute(pxr::TfToken("psycles:lens:file"));
    if (!file || !file.HasAuthoredValueOpinion()) { return true; }
    const auto error = [&](const std::string &reason) {
        diagnostics.emplace_back(prim.GetPath().GetString() + " compound lens: " + reason);
        return false;
    };
    if (camera.projection != contract::CameraProjection::perspective ||
        !(gate_width > 0.f && gate_height > 0.f && focus > 0.f)) {
        return error("a perspective camera, positive aperture dimensions and focusDistance are required");
    }
    if (camera.model.kind != contract::CameraModelKind::standard) {
        return error("a second optical projection is already enabled");
    }
    pxr::SdfAssetPath asset;
    if (!sample.attribute(file, &asset) || asset.GetResolvedPath().empty()) {
        return error("could not resolve psycles:lens:file (" + asset.GetAssetPath() + ")");
    }
    const auto iris = prim.GetAttribute(pxr::TfToken("psycles:lens:stopDiameterMm"));
    float diameter = std::numeric_limits<float>::max(); // omit for the full prescription
    if (iris && iris.HasAuthoredValueOpinion() &&
        (!sample.attribute(iris, &diameter) || !std::isfinite(diameter) || diameter <= 0.f)) {
        return error("psycles:lens:stopDiameterMm must be a positive finite float");
    }
    const auto dispersion = prim.GetAttribute(pxr::TfToken("psycles:lens:abbeNumbers"));
    pxr::VtArray<float> abbe;
    if (dispersion && dispersion.HasAuthoredValueOpinion() && !sample.attribute(dispersion, &abbe)) {
        return error("psycles:lens:abbeNumbers must be a float array in prescription order");
    }
    const float mm = 100.f * space.meters_per_unit;
    const float width = gate_width * mm, height = gate_height * mm;
    const float distance = focus * space.meters_per_unit;
    try {
        auto lens = std::make_shared<contract::CompoundLens>(io::load_pbrt_lens(
            io::image_path_from_utf8(asset.GetResolvedPath()), std::hypot(width, height), distance, diameter,
            std::span<const float>{abbe.cdata(), abbe.size()}));
        if (!lens->valid()) { return error("invalid calibrated prescription"); }
        const float focal = 1000.f * lens->effective_focal_length;
        camera.sensor = contract::CameraSensor{.lens_mm = focal, .width_mm = width, .height_mm = height};
        camera.horizontal_field_of_view = 2.f * std::atan(.5f * width / focal);
        camera.field_of_view = 2.f * std::atan(.5f * height / focal);
        camera.focal_distance = distance;
        camera.aperture_radius = lens->surfaces.back().opening;
        camera.model.kind = contract::CameraModelKind::compound_lens;
        camera.model.compound_lens = std::move(lens);
    } catch (const std::runtime_error &e) {
        return error(e.what());
    }
    return true;
}

[[nodiscard]] std::optional<contract::CameraDesc> evaluate_usd_camera_desc(
    const UsdSample &sample,
    pxr::UsdGeomXformCache &xform_cache,
    const pxr::UsdPrim &prim,
    const UsdStageSpace &space,
    const UsdLoadOptions &options,
    bool effective_enable_dof,
    std::vector<std::string> *diagnostics) {
    const pxr::UsdGeomCamera usd_cam(prim);
    const Mat4f world_usd = mat4d_to_core_mat4f(sample.world(xform_cache, prim));

    float focal_mm = 35.0f;
    float haperture = 36.0f;
    float vaperture = 20.25f;
    sample.attribute(usd_cam.GetFocalLengthAttr(), &focal_mm);
    sample.attribute(usd_cam.GetHorizontalApertureAttr(), &haperture);
    sample.attribute(usd_cam.GetVerticalApertureAttr(), &vaperture);
    const float film_radius = .5f * std::hypot(haperture, vaperture);
    detail::fit_camera_window(haperture, vaperture, options.camera_fit_aspect);
    pxr::TfToken proj_tok = pxr::UsdGeomTokens->perspective;
    sample.attribute(usd_cam.GetProjectionAttr(), &proj_tok);
    pxr::GfVec2f clip_range(0.1f, 100000.0f);
    sample.attribute(usd_cam.GetClippingRangeAttr(), &clip_range);

    contract::CameraDesc cam;
    cam.name = prim.GetName().GetString();
    cam.transform = usd_camera_transform_to_core(space, world_usd);
    cam.projection = (proj_tok == pxr::UsdGeomTokens->orthographic)
                         ? contract::CameraProjection::orthographic
                         : contract::CameraProjection::perspective;
    cam.sensor_fit = contract::CameraSensorFit::horizontal;
    if (options.use_authored_camera_model) {
        std::vector<std::string> local_diag;
        cam.model = authored_camera_model(
            sample, prim, cam.projection, focal_mm, film_radius,
            diagnostics ? *diagnostics : local_diag);
    }
    cam.sensor = contract::CameraSensor{
        .lens_mm = focal_mm,
        .width_mm = haperture,
        .height_mm = vaperture};
    cam.horizontal_field_of_view =
        2.0f * std::atan(haperture / std::max(2.0f * focal_mm, 1.0e-5f));
    cam.field_of_view =
        2.0f * std::atan(vaperture / std::max(2.0f * focal_mm, 1.0e-5f));
    cam.orthographic_scale = detail::orthographic_width(haperture, space);
    if (effective_enable_dof) {
        float f_stop = 0.f, focus_distance = 0.f;
        sample.attribute(usd_cam.GetFStopAttr(), &f_stop);
        sample.attribute(usd_cam.GetFocusDistanceAttr(), &focus_distance);
        detail::set_camera_focus(cam, space, focal_mm, f_stop, focus_distance);
        if (options.use_authored_camera_model) {
            std::vector<std::string> local_diag;
            if (!set_compound_lens(sample, prim, space, haperture, vaperture, focus_distance,
                                   cam, diagnostics ? *diagnostics : local_diag)) {
                return std::nullopt;
            }
        }
    }
    cam.near_clip = std::max(clip_range[0] * space.meters_per_unit, 1.0e-4f);
    cam.far_clip = std::max(clip_range[1] * space.meters_per_unit, cam.near_clip + 1.0f);
    return cam;
}

[[nodiscard]] bool camera_desc_equal(
    const contract::CameraDesc &a,
    const contract::CameraDesc &b) noexcept {
    auto model_eq = [&]() noexcept {
        if (a.model.kind != b.model.kind) return false;
        if (a.model.kind == contract::CameraModelKind::compound_lens) {
            const auto &x = a.model.compound_lens;
            const auto &y = b.model.compound_lens;
            if (x == y) { return true; }
            // Pupil proposals are deterministic functions of this calibrated geometry.
            return x && y && x->film_diagonal == y->film_diagonal &&
                x->effective_focal_length == y->effective_focal_length && x->dispersion == y->dispersion &&
                std::equal(x->surfaces.begin(), x->surfaces.end(),
                           y->surfaces.begin(), y->surfaces.end(),
                           [](const auto &l, const auto &r) {
                               return l.vertex_z == r.vertex_z && l.radius == r.radius &&
                                      l.opening == r.opening && l.incident_over_exit == r.incident_over_exit;
                           });
        }
        if (a.model.kind == contract::CameraModelKind::classic_3de) {
            const auto &x = a.model.classic_3de;
            const auto &y = b.model.classic_3de;
            return x.distortion == y.distortion &&
                   x.anamorphic_squeeze == y.anamorphic_squeeze &&
                   x.curvature_x == y.curvature_x &&
                   x.curvature_y == y.curvature_y &&
                   x.quartic == y.quartic &&
                   x.focal_over_radius == y.focal_over_radius;
        }
        return true;
    };
    const bool sensor_eq = a.sensor.has_value() == b.sensor.has_value() &&
        (!a.sensor || (a.sensor->lens_mm == b.sensor->lens_mm &&
                       a.sensor->width_mm == b.sensor->width_mm &&
                       a.sensor->height_mm == b.sensor->height_mm));
    return a.name == b.name &&
           a.projection == b.projection &&
           a.sensor_fit == b.sensor_fit &&
           a.transform.elements == b.transform.elements &&
           a.field_of_view == b.field_of_view &&
           a.horizontal_field_of_view == b.horizontal_field_of_view &&
           a.orthographic_scale == b.orthographic_scale &&
           a.aperture_radius == b.aperture_radius &&
           a.focal_distance == b.focal_distance &&
           a.near_clip == b.near_clip &&
           a.far_clip == b.far_clip &&
           sensor_eq &&
           model_eq();
}

[[nodiscard]] bool world_transform_might_be_time_varying(pxr::UsdPrim cur) {
    while (cur && !cur.IsPseudoRoot()) {
        if (const pxr::UsdGeomXformable xf(cur);
            xf && xf.TransformMightBeTimeVarying()) {
            return true;
        }
        cur = cur.GetParent();
    }
    return false;
}

struct AnimatedInstanceEntry {
    pxr::SdfPath prim_path;
    contract::InstanceId id{};
};

struct AnimatedLightEntry {
    pxr::SdfPath prim_path;
    contract::LightId id{};
    bool is_caustics_light{false};
    bool photon_only{false};
};

struct RetainedOpenUsdStage {
    pxr::UsdStageRefPtr stage;
    UsdLoadOptions options;
    UsdStageSpace space;
    mutable detail::RayVisibilityResolver ray_visibility;
    bool effective_enable_dof{true};
    std::vector<std::pair<pxr::SdfPath, contract::CameraId>> cameras;
    std::vector<AnimatedInstanceEntry> animated_instances;
    std::vector<AnimatedLightEntry> animated_lights;
};

// Only authored light options participate. A renderer schema fallback
// must not change the stage's default camera visibility or sidedness.
[[nodiscard]] std::optional<bool> light_bool_opinion(
    const UsdSample &sample, const pxr::UsdPrim &prim,
    const pxr::TfToken &input, const pxr::TfToken &legacy) {
    for (const auto &name : {input, legacy}) {
        const auto attr = prim.GetAttribute(name);
        bool value{};
        if (attr && attr.HasAuthoredValue() && attr.GetTypeName() == pxr::SdfValueTypeNames->Bool &&
            sample.attribute(attr, &value)) {
            return value;
        }
    }
    return std::nullopt;
}

[[nodiscard]] std::optional<bool> render_light_geometry(
    const UsdSample &sample, const pxr::UsdPrim &prim) {
    static const pxr::TfToken input("inputs:karma:light:renderlightgeo");
    static const pxr::TfToken legacy("karma:light:renderlightgeo");
    return light_bool_opinion(sample, prim, input, legacy);
}

[[nodiscard]] std::optional<contract::LightDesc> evaluate_usd_analytic_light(
    const UsdSample &sample,
    pxr::UsdGeomXformCache &xform_cache,
    const pxr::UsdPrim &prim,
    const UsdStageSpace &space,
    const UsdLoadOptions &options,
    detail::RayVisibilityResolver &ray_visibility,
    bool is_caustics_light,
    bool photon_only,
    std::vector<std::string> *diagnostics) {
    const pxr::UsdLuxLightAPI lapi(prim);
    pxr::GfVec3f col(1.0f, 1.0f, 1.0f);
    float intensity = 1.0f;
    float exposure = 0.0f;
    bool normalize = false;
    sample.attribute(lapi.GetColorAttr(), &col);
    apply_usd_lux_color_temperature(sample, prim, lapi, col);
    sample.attribute(lapi.GetIntensityAttr(), &intensity);
    sample.attribute(lapi.GetExposureAttr(), &exposure);
    sample.attribute(lapi.GetNormalizeAttr(), &normalize);

    const Mat4f world_usd = mat4d_to_core_mat4f(sample.world(xform_cache, prim));
    const auto lt = usd_light_transform_to_core(space, world_usd);

    contract::LightDesc light;
    light.name = prim.GetName().GetString();
    light.is_caustics_light = is_caustics_light;
    light.photon_only = photon_only;
    light.transform = lt.transform;
    light.color = {col[0], col[1], col[2]};
    light.power = intensity * std::exp2(exposure);
    light.normalize = normalize;
    const auto opinions = ray_visibility.resolve(sample, prim);
    // Ray-specific primvars take precedence, then visibleInPrimaryRay.
    // Rendering the emitter has no bearing on direct illumination or linking.
    const bool distant = prim.IsA<pxr::UsdLuxDistantLight>();
    bool primary_default = render_light_geometry(sample, prim).value_or(
        distant || options.default_light_camera_visibility);
    if (!distant) {
        static const pxr::TfToken visible_token("visibleInPrimaryRay");
        const auto attr = prim.GetAttribute(visible_token);
        bool visible = false;
        if (attr && attr.GetTypeName() == pxr::SdfValueTypeNames->Bool &&
            sample.attribute(attr, &visible)) {
            primary_default = visible;
            light.opaque_to_camera = visible && !opinions.primary.has_value();
        }
    }
    light.visibility_mask = opinions.resolved(primary_default);
    sample.attribute(lapi.GetDiffuseAttr(), &light.diffuse);
    sample.attribute(lapi.GetSpecularAttr(), &light.specular);
    if (const auto shadow_enable = prim.GetAttribute(pxr::TfToken("inputs:shadow:enable"))) {
        sample.attribute(shadow_enable, &light.cast_shadow);
    }

    constexpr float kPi = 3.14159265358979323846f;
    const float usd_area_norm_scale =
        (space.meters_per_unit > 0.0f)
            ? (space.meters_per_unit * space.meters_per_unit)
            : 1.0f;
    const bool is_disk = prim.IsA<pxr::UsdLuxDiskLight>();
    const bool is_rect = prim.IsA<pxr::UsdLuxRectLight>();
    const bool is_sphere = prim.IsA<pxr::UsdLuxSphereLight>();
    if (is_disk || is_rect) {
        static const pxr::TfToken input("inputs:karma:light:singlesided");
        static const pxr::TfToken legacy("karma:light:singlesided");
        light.two_sided = !light_bool_opinion(sample, prim, input, legacy).value_or(true);
    }
    if (is_disk || is_rect || is_sphere) {
        float half_deg = 90.0f;
        float softness = 0.0f;
        const bool has_angle = read_shaping_cone(sample, prim, half_deg, softness);
        // An unshaped sphere emits in all directions. An explicit 90 degree
        // cone restricts it to the front hemisphere even at zero softness.
        const bool shaped = is_sphere ? (half_deg <= 90.f && (has_angle || softness > 0.f))
                                      : (half_deg < 90.f || softness > 0.f);
        if (shaped && std::isfinite(half_deg) && std::isfinite(softness)) {
            if (half_deg <= 0.f) {
                light.power = 0.f;
            } else {
                light.angular_cone = true;
                light.spot_angle = half_deg * (2.f * kPi / 180.f);
                light.spot_smooth = std::clamp(softness, 0.f, 1.f);
            }
        }
    }
    if (is_rect) {
        const pxr::UsdLuxRectLight rect(prim);
        float w = 1.0f, h = 1.0f;
        sample.attribute(rect.GetWidthAttr(), &w);
        sample.attribute(rect.GetHeightAttr(), &h);
        light.type = contract::LightType::area;
        light.power *= kPi;
        if (light.normalize) {
            light.power *= usd_area_norm_scale;
        }
        light.size = w * lt.scale.x;
        light.size_y = h * lt.scale.y;
    } else if (is_disk) {
        const pxr::UsdLuxDiskLight disk(prim);
        float r = 0.5f;
        sample.attribute(disk.GetRadiusAttr(), &r);
        // The cone restricts the disk's emission. Keep the emitting plane
        // and its affine radii, including for off-axis and specular hits.
        light.type = contract::LightType::area;
        light.power *= kPi;
        if (light.normalize) {
            light.power *= usd_area_norm_scale;
        }
        light.ellipse = true;
        light.size = 2.0f * r * lt.scale.x;
        light.size_y = 2.0f * r * lt.scale.y;
    } else if (prim.IsA<pxr::UsdLuxCylinderLight>()) {
        const pxr::UsdLuxCylinderLight cylinder(prim);
        float length = 1.0f, radius = 0.5f;
        sample.attribute(cylinder.GetLengthAttr(), &length);
        sample.attribute(cylinder.GetRadiusAttr(), &radius);
        if (!(length > 0.0f && radius > 0.0f)) {
            if (diagnostics) {
                diagnostics->emplace_back("Zero-area or invalid CylinderLight: " +
                                          prim.GetPath().GetString());
            }
            return std::nullopt;
        }
        light.type = contract::LightType::cylinder;
        light.transform = usd_transform_to_core(space, world_usd);
        light.size = length;
        light.size_y = radius;
        light.power *= kPi;
        if (light.normalize) {
            light.power *= usd_area_norm_scale;
        }
        light.is_sphere = false;
    } else if (is_sphere) {
        const pxr::UsdLuxSphereLight sph(prim);
        float r = 0.5f;
        bool treat_as_point = false;
        sample.attribute(sph.GetRadiusAttr(), &r);
        sample.attribute(sph.GetTreatAsPointAttr(), &treat_as_point);
        if (treat_as_point) {
            r = 0.0f;
        }

        light.size = std::max(r * lt.scale.x, 0.0f);
        light.type = light.angular_cone ? contract::LightType::spot : contract::LightType::point;
        light.is_sphere = !treat_as_point && (light.size > 0.0f);
        light.power *= kPi;
        if (light.size > 0.0f) {
            if (light.normalize) {
                light.power *= usd_area_norm_scale;
            }
        } else {
            light.power *= usd_area_norm_scale;
        }
    } else {
        const pxr::UsdLuxDistantLight dist(prim);
        float angle_deg = 0.53f;
        sample.attribute(dist.GetAngleAttr(), &angle_deg);
        constexpr float kDegToRad = 3.14159265358979323846f / 180.0f;
        light.type = contract::LightType::distant;
        light.angle = angle_deg * kDegToRad;
    }
    return light;
}

[[nodiscard]] bool light_desc_equal(
    const contract::LightDesc &a,
    const contract::LightDesc &b) noexcept {
    return a.name == b.name &&
           a.type == b.type &&
           a.transform.elements == b.transform.elements &&
           a.color.x == b.color.x && a.color.y == b.color.y && a.color.z == b.color.z &&
           a.power == b.power &&
           a.normalize == b.normalize &&
           a.size == b.size &&
           a.size_y == b.size_y &&
           a.angle == b.angle &&
           a.spread == b.spread &&
           a.spot_angle == b.spot_angle &&
           a.spot_smooth == b.spot_smooth &&
           a.angular_cone == b.angular_cone &&
           a.two_sided == b.two_sided &&
           a.is_sphere == b.is_sphere &&
           a.ellipse == b.ellipse &&
           a.cast_shadow == b.cast_shadow &&
           a.use_mis == b.use_mis &&
           a.is_portal == b.is_portal &&
           a.is_caustics_light == b.is_caustics_light &&
           a.photon_only == b.photon_only &&
           a.diffuse == b.diffuse &&
           a.specular == b.specular &&
           a.opaque_to_camera == b.opaque_to_camera &&
           a.visibility_mask == b.visibility_mask;
}

struct ReconcileChecksum128 {
    std::uint64_t sum_lo{};
    std::uint64_t sum_hi{};
    std::uint64_t xor_lo{};
    std::uint64_t xor_hi{};
    std::uint64_t count{};

    [[nodiscard]] static std::pair<std::uint64_t, std::uint64_t> hash_id(
        std::string_view tag,
        std::string_view canonical_id) noexcept {
        auto mix64 = [](std::uint64_t x) noexcept {
            x += 0x9e3779b97f4a7c15ull;
            x = (x ^ (x >> 30u)) * 0xbf58476d1ce4e5b9ull;
            x = (x ^ (x >> 27u)) * 0x94d049bb133111ebull;
            return x ^ (x >> 31u);
        };
        std::uint64_t h0 = 0xcbf29ce484222325ull;
        std::uint64_t h1 = 0x517cc1b727220a95ull;
        for (const unsigned char c : tag) {
            h0 = (h0 ^ c) * 0x100000001b3ull;
            h1 = mix64(h1 ^ (static_cast<std::uint64_t>(c) + 0x9e3779b97f4a7c15ull));
        }
        h0 = (h0 ^ 0xffull) * 0x100000001b3ull;
        h1 = mix64(h1 ^ 0x9e3779b97f4a7d14ull);
        for (const unsigned char c : canonical_id) {
            h0 = (h0 ^ c) * 0x100000001b3ull;
            h1 = mix64(h1 ^ (static_cast<std::uint64_t>(c) + 0x9e3779b97f4a7c15ull));
        }
        h0 = mix64(h0 ^ static_cast<std::uint64_t>(canonical_id.size()));
        h1 = mix64(h1 ^ h0 ^ 0xd6e8feb86659fd93ull);
        return {h0, h1};
    }

    void add(std::string_view tag, std::string_view canonical_id) noexcept {
        const auto [lo, hi] = hash_id(tag, canonical_id);
        add_hash(lo, hi);
    }

    void add_hash(std::uint64_t lo, std::uint64_t hi) noexcept {
        const std::uint64_t new_lo = sum_lo + lo;
        const std::uint64_t carry = (new_lo < sum_lo) ? 1ull : 0ull;
        sum_lo = new_lo;
        sum_hi += hi + carry;
        xor_lo ^= lo;
        xor_hi ^= hi;
        ++count;
    }

    void merge(const ReconcileChecksum128 &other) noexcept {
        const std::uint64_t new_lo = sum_lo + other.sum_lo;
        const std::uint64_t carry = (new_lo < sum_lo) ? 1ull : 0ull;
        sum_lo = new_lo;
        sum_hi += other.sum_hi + carry;
        xor_lo ^= other.xor_lo;
        xor_hi ^= other.xor_hi;
        count += other.count;
    }

    [[nodiscard]] static std::string to_hex(std::uint64_t hi, std::uint64_t lo) {
        static constexpr char kHex[] = "0123456789abcdef";
        std::string out(32u, '0');
        for (int i = 0; i < 16; ++i) {
            out[static_cast<std::size_t>(15 - i)] = kHex[(hi >> (i * 4)) & 0xfu];
            out[static_cast<std::size_t>(31 - i)] = kHex[(lo >> (i * 4)) & 0xfu];
        }
        return out;
    }

    [[nodiscard]] std::string sum_hex() const { return to_hex(sum_hi, sum_lo); }
    [[nodiscard]] std::string xor_hex() const { return to_hex(xor_hi, xor_lo); }
};

// Each expand_pi invocation has a fixed parent identity and PI path. Keep
// just the running states through '#' here. The independent verifier still
// runs ReconcileChecksum128::hash_id over every complete canonical string.
struct PiPlacementHashPrefix {
    std::uint64_t h0{0xcbf29ce484222325ull};
    std::uint64_t h1{0x517cc1b727220a95ull};
    std::size_t prefix_size{};
    std::uint64_t uses{};

    static std::uint64_t mix64(std::uint64_t x) noexcept {
        x += 0x9e3779b97f4a7c15ull;
        x = (x ^ (x >> 30u)) * 0xbf58476d1ce4e5b9ull;
        x = (x ^ (x >> 27u)) * 0x94d049bb133111ebull;
        return x ^ (x >> 31u);
    }
    static void append(std::uint64_t &a, std::uint64_t &b, std::string_view bytes) noexcept {
        for (const unsigned char c : bytes) {
            a = (a ^ c) * 0x100000001b3ull;
            b = mix64(b ^ (static_cast<std::uint64_t>(c) + 0x9e3779b97f4a7c15ull));
        }
    }
    PiPlacementHashPrefix(std::string_view tag, std::string_view prefix) noexcept
        : prefix_size{prefix.size()} {
        append(h0, h1, tag);
        h0 = (h0 ^ 0xffull) * 0x100000001b3ull;
        h1 = mix64(h1 ^ 0x9e3779b97f4a7d14ull);
        append(h0, h1, prefix);
    }
    void add(ReconcileChecksum128 &digest, std::string_view canonical_id) noexcept {
        auto a = h0;
        auto b = h1;
        append(a, b, canonical_id.substr(prefix_size));
        a = mix64(a ^ static_cast<std::uint64_t>(canonical_id.size()));
        b = mix64(b ^ a ^ 0xd6e8feb86659fd93ull);
        digest.add_hash(a, b);
        ++uses;
    }
};

// MurmurHash3 x64 128, seed zero, on five explicit 16-byte little-endian
// blocks. No record padding, host endianness, float formatting or page order
// enters the checksum. Include the template's resolved geometry and visibility.
void hash_partition_record(ReconcileChecksum128 &digest, const contract::PartitionedInstanceRecord &r,
                           const contract::PartitionedInstanceTemplate &tpl) noexcept {
    std::uint64_t a = 0, b = 0;
    const auto block = [&](std::uint64_t x, std::uint64_t y) {
        constexpr std::uint64_t c1 = 0x87c37b91114253d5ull, c2 = 0x4cf5ad432745937full;
        a ^= std::rotl(x * c1, 31) * c2;
        a = (std::rotl(a, 27) + b) * 5u + 0x52dce729u;
        b ^= std::rotl(y * c2, 33) * c1;
        b = (std::rotl(b, 31) + a) * 5u + 0x38495ab5u;
    };
    block(std::uint64_t{r.global_id} | (std::uint64_t{r.template_index} << 32), tpl.template_instance_id.value);
    block(tpl.geometry.value, tpl.ray_visibility);
    const auto pair = [&](unsigned i) {
        return std::uint64_t{std::bit_cast<std::uint32_t>(r.transform_3x4[i])} |
               (std::uint64_t{std::bit_cast<std::uint32_t>(r.transform_3x4[i + 1])} << 32);
    };
    for (unsigned i = 0; i < r.transform_3x4.size(); i += 4) block(pair(i), pair(i + 2));
    const auto finalize = [](std::uint64_t v) {
        v = (v ^ (v >> 33)) * 0xff51afd7ed558ccdull;
        v = (v ^ (v >> 33)) * 0xc4ceb9fe1a85ec53ull;
        return v ^ (v >> 33);
    };
    a ^= 80u;
    b ^= 80u;
    a += b;
    b += a;
    a = finalize(a);
    b = finalize(b);
    a += b;
    b += a;
    digest.add_hash(a, b);
}

struct PartitionRecordTiming {
    double wall_ms{};
    std::optional<double> thread_cpu_ms{0.0};

    static std::optional<double> thread_ms() {
#ifdef _WIN32
        FILETIME created, exited, kernel, user;
        if (GetThreadTimes(GetCurrentThread(), &created, &exited, &kernel, &user)) {
            const auto ticks = [](FILETIME t) {
                return (std::uint64_t{t.dwHighDateTime} << 32) | t.dwLowDateTime;
            };
            return static_cast<double>(ticks(kernel) + ticks(user)) / 10000.0;
        }
#elif defined(CLOCK_THREAD_CPUTIME_ID)
        timespec t{};
        if (clock_gettime(CLOCK_THREAD_CPUTIME_ID, &t) == 0) return t.tv_sec * 1000.0 + t.tv_nsec / 1.0e6;
#endif
        return std::nullopt;
    }

    template<typename F>
    bool measure(F &&work) {
        const auto begin = std::chrono::steady_clock::now();
        const auto cpu_begin = thread_ms();
        const bool ok = work();
        const auto cpu_end = thread_ms();
        if (thread_cpu_ms && cpu_begin && cpu_end) *thread_cpu_ms += *cpu_end - *cpu_begin;
        else thread_cpu_ms.reset();
        wall_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - begin).count();
        return ok;
    }
};

[[nodiscard]] std::string escape_json_str(std::string_view sv) {
    std::string out;
    out.reserve(sv.size() + 8u);
    for (const char c : sv) {
        switch (c) {
            case '"': out.append("\\\""); break;
            case '\\': out.append("\\\\"); break;
            case '\n': out.append("\\n"); break;
            case '\r': out.append("\\r"); break;
            case '\t': out.append("\\t"); break;
            default:
                if (static_cast<unsigned char>(c) < 0x20u) {
                    char buf[7];
                    std::snprintf(buf, sizeof(buf), "\\u%04x",
                                  static_cast<unsigned int>(static_cast<unsigned char>(c)));
                    out.append(buf);
                } else {
                    out.push_back(c);
                }
                break;
        }
    }
    return out;
}

[[nodiscard]] const pxr::TfToken &material_binding_purpose(UsdMaterialPurpose purpose) {
    switch (purpose) {
        case UsdMaterialPurpose::preview: return pxr::UsdShadeTokens->preview;
        case UsdMaterialPurpose::full: return pxr::UsdShadeTokens->full;
        default: return pxr::UsdShadeTokens->allPurpose;
    }
}


[[nodiscard]] std::filesystem::path resolve_asset_disk_path(
    const pxr::SdfAssetPath &asset,
    const std::filesystem::path &stage_dir) {
    if (!asset.GetResolvedPath().empty()) {
        std::filesystem::path p{asset.GetResolvedPath()};
        if (!is_apple_double(p)) {
            return p.lexically_normal();
        }
    }
    const auto &raw = asset.GetAssetPath();
    if (!raw.empty()) {
        std::filesystem::path p{raw};
        if (p.is_relative()) {
            p = stage_dir / p;
        }
        if (!is_apple_double(p)) {
            return p.lexically_normal();
        }
    }
    return {};
}

// Decode only the token itself. Percent-escaped characters elsewhere
// in a resource name can be significant to the USD resolver.
[[nodiscard]] std::string normalize_udim_token(std::string path) {
    const auto lower = to_lower_ascii(path);
    const auto encoded = lower.find("%3cudim%3e");
    if (encoded != std::string::npos) {
        path.replace(encoded, 10u, "<UDIM>");
    } else if (const auto raw = lower.find("<udim>"); raw != std::string::npos) {
        path.replace(raw, 6u, "<UDIM>");
    }
    return path;
}

[[nodiscard]] std::filesystem::path resolve_shader_asset(
    const pxr::SdfAssetPath &asset, const pxr::UsdAttribute &attr,
    const UsdSample &sample, const std::filesystem::path &stage_dir) {
    const auto path = normalize_udim_token(asset.GetAssetPath());
    if (path.find("<UDIM>") == std::string::npos) {
        return resolve_asset_disk_path(asset, stage_dir);
    }
    // A template has no resolved file. Its value may originate in a
    // referenced layer several levels away from the composed root.
    std::filesystem::path anchor = stage_dir;
    const auto disk = io::image_path_from_utf8(path);
    if (disk.is_relative()) {
        for (const auto &spec : attr.GetPropertyStack(sample.time_for(attr))) {
            const auto &layer = spec->GetLayer();
            if (!spec->HasDefaultValue() && !layer->GetNumTimeSamplesForPath(spec->GetPath())) continue;
            if (!layer->GetRealPath().empty()) {
                anchor = io::image_path_from_utf8(layer->GetRealPath()).parent_path();
            }
            break;
        }
    }
    return std::filesystem::absolute(anchor / disk).lexically_normal();
}

[[nodiscard]] std::optional<UsdShaderValue> vt_to_usd_shader_value(
    const pxr::VtValue &val,
    const pxr::UsdAttribute &source, const UsdSample &sample,
    const std::filesystem::path &stage_dir) {
    if (val.IsEmpty()) {
        return std::nullopt;
    }
    if (val.IsHolding<float>()) {
        return val.UncheckedGet<float>();
    }
    if (val.IsHolding<double>()) {
        return val.UncheckedGet<double>();
    }
    if (val.IsHolding<int>()) {
        return static_cast<std::int64_t>(val.UncheckedGet<int>());
    }
    if (val.IsHolding<std::int64_t>()) {
        return val.UncheckedGet<std::int64_t>();
    }
    if (val.IsHolding<bool>()) {
        return val.UncheckedGet<bool>();
    }
    if (val.IsHolding<pxr::GfVec2f>()) {
        const auto v = val.UncheckedGet<pxr::GfVec2f>();
        return Vec2f{v[0], v[1]};
    }
    if (val.IsHolding<pxr::GfVec2d>()) {
        const auto v = val.UncheckedGet<pxr::GfVec2d>();
        return Vec2f{static_cast<float>(v[0]), static_cast<float>(v[1])};
    }
    if (val.IsHolding<pxr::GfVec3f>()) {
        const auto v = val.UncheckedGet<pxr::GfVec3f>();
        return Vec3f{v[0], v[1], v[2]};
    }
    if (val.IsHolding<pxr::GfVec3d>()) {
        const auto v = val.UncheckedGet<pxr::GfVec3d>();
        return Vec3f{static_cast<float>(v[0]),
                     static_cast<float>(v[1]),
                     static_cast<float>(v[2])};
    }
    if (val.IsHolding<pxr::GfVec4f>()) {
        const auto v = val.UncheckedGet<pxr::GfVec4f>();
        return Vec4f{v[0], v[1], v[2], v[3]};
    }
    if (val.IsHolding<pxr::TfToken>()) {
        return val.UncheckedGet<pxr::TfToken>().GetString();
    }
    if (val.IsHolding<std::string>()) {
        return val.UncheckedGet<std::string>();
    }
    if (val.IsHolding<pxr::SdfAssetPath>()) {
        const auto p = resolve_shader_asset(
            val.UncheckedGet<pxr::SdfAssetPath>(), source, sample, stage_dir);
        return UsdShaderAsset{.path = io::image_path_utf8(p)};
    }
    return std::nullopt;
}

[[nodiscard]] std::string signature_of_value(const UsdShaderValue &val) {
    std::ostringstream os;
    // Mesh override cache keys must distinguish adjacent authored values.
    os.precision(std::holds_alternative<double>(val)
                     ? std::numeric_limits<double>::max_digits10
                     : std::numeric_limits<float>::max_digits10);
    std::visit(
        [&](const auto &v) {
            using T = std::decay_t<decltype(v)>;
            if constexpr (std::is_same_v<T, Vec2f>) {
                os << "v2(" << v.x << ',' << v.y << ')';
            } else if constexpr (std::is_same_v<T, Vec3f>) {
                os << "v3(" << v.x << ',' << v.y << ',' << v.z << ')';
            } else if constexpr (std::is_same_v<T, Vec4f>) {
                os << "v4(" << v.x << ',' << v.y << ',' << v.z << ',' << v.w << ')';
            } else if constexpr (std::is_same_v<T, UsdShaderAsset>) {
                os << "a(" << v.path << ')';
            } else if constexpr (std::is_same_v<T, bool>) {
                os << "b(" << (v ? 1 : 0) << ')';
            } else {
                os << v;
            }
        },
        val);
    return os.str();
}

struct LoadedEnvPreview {
    std::uint32_t width{};
    std::uint32_t height{};
    std::vector<Vec3f> pixels;
};

[[nodiscard]] float srgb_to_linear_channel(float c) noexcept {
    c = std::clamp(c, 0.0f, 1.0f);
    if (c <= 0.04045f) {
        return c / 12.92f;
    }
    return std::pow((c + 0.055f) / 1.055f, 2.4f);
}

#ifdef PSYCLES_USD_HAS_OIIO
[[nodiscard]] auto open_stage_image(
    const std::filesystem::path &path, std::vector<std::string> &diagnostics) {
    auto input = OIIO::ImageInput::open(io::image_read_name(path));
    if (!input) {
        const auto reason = OIIO::geterror();
        if (!reason.empty()) {
            diagnostics.emplace_back("OpenImageIO could not open '" +
                                     io::image_path_utf8(path) + "': " + reason);
        }
    }
    return input;
}
#endif

[[nodiscard]] std::optional<ImageDesc> load_image_for_stage(
    const std::filesystem::path &disk_path,
    ImageColorSpace color_space,
    std::uint32_t texture_limit,
    std::vector<std::string> &diagnostics,
    LoadedEnvPreview *env_preview_out = nullptr) {
    if (disk_path.empty() || is_apple_double(disk_path)) {
        return std::nullopt;
    }
    if (!std::filesystem::exists(disk_path)) {
        diagnostics.push_back("Missing image file '" + disk_path.string() + "'");
        return std::nullopt;
    }

    const auto ext = to_lower_ascii(disk_path.extension().string());
    if (ext == ".ptx") {
        ImageDesc image;
        image.name = disk_path.filename().string();
        image.source_format = "ptex";
        image.color_space = color_space;
        image.alpha_type = ImageAlphaType::straight;
        image.width = 0u;
        image.height = 0u;
        image.source_path = disk_path.string();
        return image;
    }
    const bool is_hdr_ext = (ext == ".exr" || ext == ".hdr" || ext == ".tex" ||
                             ext == ".tif" || ext == ".tiff" || ext == ".pfm");

#ifdef PSYCLES_USD_HAS_OIIO
    const auto source_image = [&](int width, int height) {
        ImageDesc image;
        image.name = disk_path.filename().string();
        image.source_format = ext.starts_with('.') ? ext.substr(1u) : ext;
        image.color_space = color_space;
        image.width = static_cast<std::uint32_t>(width);
        image.height = static_cast<std::uint32_t>(height);
        image.source_path = disk_path.string();
        return image;
    };
    if (texture_limit == 0u && env_preview_out == nullptr &&
        ext != ".tex" && ext != ".tif" && ext != ".tiff") {
        // Preserve the original container and mip chain. The renderer can
        // load file-backed images on demand, with or without a VT cache.
        auto input = open_stage_image(disk_path, diagnostics);
        if (!input || input->spec().width <= 0 || input->spec().height <= 0) {
            diagnostics.push_back(
                "Unable to read image metadata '" + disk_path.string() + "'");
            return std::nullopt;
        }
        return source_image(input->spec().width, input->spec().height);
    }
    if (texture_limit > 0u || ext == ".tex" || ext == ".tif" || ext == ".tiff" ||
        env_preview_out != nullptr) {
        auto in = open_stage_image(disk_path, diagnostics);
        if (in) {
            int chosen_subimage = 0;
            int chosen_miplevel = 0;
            OIIO::ImageSpec chosen_spec = in->spec();
            auto maybe_select = [&](int sub, int mip, const OIIO::ImageSpec &s) {
                if (sub == 0 && mip == 0) {
                    chosen_subimage = 0;
                    chosen_miplevel = 0;
                    chosen_spec = s;
                    return;
                }
                if (texture_limit == 0u) {
                    return;
                }
                const int cmax = std::max(chosen_spec.width, chosen_spec.height);
                const int smax = std::max(s.width, s.height);
                const int lim = static_cast<int>(texture_limit);
                if ((cmax < lim && smax > cmax) ||
                    (smax >= lim && smax < cmax)) {
                    chosen_subimage = sub;
                    chosen_miplevel = mip;
                    chosen_spec = s;
                }
            };
            int mip = 0;
            while (in->seek_subimage(0, mip)) {
                maybe_select(0, mip, in->spec());
                ++mip;
            }
            if (mip <= 1) {
                int sub = 1;
                while (in->seek_subimage(sub, 0)) {
                    maybe_select(sub, 0, in->spec());
                    ++sub;
                }
            }

            if (in->seek_subimage(chosen_subimage, chosen_miplevel)) {
                const int w = std::max(chosen_spec.width, 1);
                const int h = std::max(chosen_spec.height, 1);
                const int nch = std::clamp(chosen_spec.nchannels, 1, 4);
                std::vector<float> pixels(
                    static_cast<std::size_t>(w) *
                    static_cast<std::size_t>(h) *
                    static_cast<std::size_t>(nch),
                    0.0f);
                const bool read_ok = in->read_image(
                    chosen_subimage, chosen_miplevel, 0, nch,
                    OIIO::TypeDesc::FLOAT, pixels.data());
                in->close();
                if (read_ok) {
                    if (is_hdr_ext) {
                        for (float &v : pixels) {
                            v = std::isfinite(v) ? std::max(v, 0.0f) : 0.0f;
                        }
                    }
                    int dst_w = w;
                    int dst_h = h;
                    OIIO::ImageBuf src_buf(
                        OIIO::ImageSpec(w, h, nch, OIIO::TypeDesc::FLOAT),
                        pixels.data());
                    OIIO::ImageBuf out_buf;
                    const bool need_resize =
                        (texture_limit > 0u &&
                         (w > static_cast<int>(texture_limit) ||
                          h > static_cast<int>(texture_limit)));
                    if (need_resize) {
                        const double scale =
                            static_cast<double>(texture_limit) /
                            static_cast<double>(std::max(w, h));
                        dst_w = std::max(1, static_cast<int>(std::lround(w * scale)));
                        dst_h = std::max(1, static_cast<int>(std::lround(h * scale)));
                        out_buf.reset(OIIO::ImageSpec(
                            dst_w, dst_h, nch, OIIO::TypeDesc::FLOAT));
                        OIIO::ImageBufAlgo::resize(
                            out_buf, src_buf, "triangle", 0.0f,
                            OIIO::ROI(0, dst_w, 0, dst_h, 0, 1, 0, nch));
                    } else {
                        out_buf = std::move(src_buf);
                    }

                    if (env_preview_out != nullptr) {
                        int pw = dst_w;
                        int ph = dst_h;
                        if (pw > 512 || ph > 256) {
                            const double ps = std::min(
                                512.0 / static_cast<double>(dst_w),
                                256.0 / static_cast<double>(dst_h));
                            pw = std::max(1, static_cast<int>(std::lround(dst_w * ps)));
                            ph = std::max(1, static_cast<int>(std::lround(dst_h * ps)));
                        }
                        OIIO::ImageBuf pv_buf;
                        const OIIO::ImageBuf *src_pv = &out_buf;
                        if (pw != dst_w || ph != dst_h) {
                            pv_buf.reset(OIIO::ImageSpec(
                                pw, ph, nch, OIIO::TypeDesc::FLOAT));
                            OIIO::ImageBufAlgo::resize(
                                pv_buf, out_buf, "triangle", 0.0f,
                                OIIO::ROI(0, pw, 0, ph, 0, 1, 0, nch));
                            src_pv = &pv_buf;
                        }
                        const auto *pptr =
                            static_cast<const float *>(src_pv->localpixels());
                        if (pptr != nullptr) {
                            const std::size_t npx =
                                static_cast<std::size_t>(pw) *
                                static_cast<std::size_t>(ph);
                            env_preview_out->width = static_cast<std::uint32_t>(pw);
                            env_preview_out->height = static_cast<std::uint32_t>(ph);
                            env_preview_out->pixels.resize(npx);
                            const bool lin_from_srgb =
                                (color_space == ImageColorSpace::srgb);
                            for (std::size_t i = 0u; i < npx; ++i) {
                                const float *px =
                                    pptr + i * static_cast<std::size_t>(nch);
                                float r = px[0];
                                float g = (nch >= 2) ? px[1] : r;
                                float b = (nch >= 3) ? px[2] : r;
                                r = std::isfinite(r) ? std::max(r, 0.0f) : 0.0f;
                                g = std::isfinite(g) ? std::max(g, 0.0f) : 0.0f;
                                b = std::isfinite(b) ? std::max(b, 0.0f) : 0.0f;
                                if (lin_from_srgb) {
                                    r = srgb_to_linear_channel(r);
                                    g = srgb_to_linear_channel(g);
                                    b = srgb_to_linear_channel(b);
                                }
                                env_preview_out->pixels[i] = {r, g, b};
                            }
                        }
                    }

                    // The importance table has its own resolution. Capturing it
                    // must not flatten authored mips or round the radiance
                    // texture through a new half-float image.
                    if (env_preview_out && texture_limit == 0u &&
                        (ext == ".exr" || ext == ".hdr") && chosen_subimage == 0 &&
                        chosen_miplevel == 0 && chosen_spec.nchannels == nch) {
                        return source_image(w, h);
                    }

                    const std::string out_ext = is_hdr_ext ? "exr" : "png";
                    const std::string hint =
                        disk_path.stem().string() + "." + out_ext;
                    OIIO::ImageSpec enc_spec(
                        dst_w, dst_h, nch,
                        is_hdr_ext ? OIIO::TypeDesc::HALF
                                   : OIIO::TypeDesc::UINT8);
                    if (is_hdr_ext) {
                        enc_spec.attribute("compression", "zip");
                        // The generated container is part of the persistent VT key.
                        // Omit OIIO's default wall-clock capture time.
                        enc_spec.attribute("DateTime", "");
                    }
                    std::vector<std::uint8_t> encoded;
                    OIIO::Filesystem::IOVecOutput io_out(encoded);
                    if (auto out = OIIO::ImageOutput::create(hint, &io_out);
                        out && out->set_ioproxy(&io_out) &&
                        out->open(hint, enc_spec) &&
                        out->write_image(
                            OIIO::TypeDesc::FLOAT,
                            out_buf.localpixels())) {
                        out->close();
                        ImageDesc desc;
                        desc.name = hint;
                        desc.source_format = out_ext;
                        desc.color_space = color_space;
                        desc.width = static_cast<std::uint32_t>(dst_w);
                        desc.height = static_cast<std::uint32_t>(dst_h);
                        desc.source_path = disk_path.string();
                        desc.encoded_data = std::move(encoded);
                        return desc;
                    }
                }
            } else {
                in->close();
            }
        }
    }
#endif

    // Raw file fallback when texture_limit doesn't require transcoding.
    if (ext == ".tex" || ext == ".tif" || ext == ".tiff") {
        diagnostics.push_back(
            "Unable to decode .tex image '" + disk_path.string() + "'");
        return std::nullopt;
    }
    std::ifstream ifs(disk_path, std::ios::binary | std::ios::ate);
    if (!ifs) {
        diagnostics.push_back(
            "Unable to open image '" + disk_path.string() + "'");
        return std::nullopt;
    }
    const auto sz = static_cast<std::size_t>(ifs.tellg());
    ifs.seekg(0);
    std::vector<std::uint8_t> raw(sz);
    if (!ifs.read(reinterpret_cast<char *>(raw.data()),
                  static_cast<std::streamsize>(sz))) {
        return std::nullopt;
    }
    ImageDesc desc;
    desc.name = disk_path.filename().string();
    desc.source_format = ext.starts_with('.') ? ext.substr(1u) : ext;
    desc.color_space = color_space;
    desc.source_path = disk_path.string();
    desc.encoded_data = std::move(raw);
    return desc;
}

// Directory enumeration avoids probing every possible tile per texture.
// Cache the directory listing for the lifetime of this single stage import.
struct UdimFiles {
    std::map<std::filesystem::path, std::vector<std::string>> directories;

    [[nodiscard]] std::optional<ImageDesc> load(
        const std::filesystem::path &pattern, ImageColorSpace cs, std::uint32_t limit,
        std::vector<std::string> &diagnostics) {
        const auto filename = io::image_path_utf8(pattern.filename());
        const auto token = filename.find("<UDIM>");
        if (token == std::string::npos || filename.find("<UDIM>", token + 6u) != std::string::npos) {
            diagnostics.push_back("Expected one UDIM token in the filename: " + io::image_path_utf8(pattern));
            return std::nullopt;
        }
        const auto directory = pattern.parent_path();
        auto [it, inserted] = directories.try_emplace(directory);
        if (inserted) {
            std::error_code ec;
            for (std::filesystem::directory_iterator file(io::image_read_path(directory, 2u), ec), end;
                 !ec && file != end; file.increment(ec)) {
                if (!is_apple_double(file->path())) {
                    it->second.push_back(io::image_path_utf8(file->path().filename()));
                }
            }
            if (ec) {
                it->second.clear();
                diagnostics.push_back("Cannot list UDIM directory " + io::image_path_utf8(directory) + ": " + ec.message());
            }
        }

        ImageDesc desc;
        desc.name = filename;
        desc.source_path = io::image_path_utf8(pattern);
        desc.color_space = cs;
        const auto extension = to_lower_ascii(io::image_path_utf8(pattern.extension()));
        desc.source_format = extension.starts_with('.') ? extension.substr(1u) : extension;
        auto &tiles = desc.udim.emplace().tiles;
        const auto match_key = [](const std::string &s) {
#ifdef _WIN32
            return to_lower_ascii(s);
#else
            return std::string_view{s};
#endif
        };
        const auto key = match_key(filename);
        const std::string_view prefix{key.data(), token};
        const std::string_view suffix{key.data() + token + 6u, key.size() - token - 6u};
        for (const auto &entry : it->second) {
            if (entry.size() != prefix.size() + 4u + suffix.size()) continue;
            const auto name = match_key(entry);
            if (!name.starts_with(prefix) || !name.ends_with(suffix)) continue;
            std::uint32_t tile_id{};
            const auto digits = name.data() + token;
            const auto [ptr, err] = std::from_chars(digits, digits + 4u, tile_id);
            if (err != std::errc{} || ptr != digits + 4u || tile_id < 1001u) continue;
            const auto disk_path = directory / io::image_path_from_utf8(entry);
            ImageUdimTileDesc tile;
            tile.tile_id = tile_id;
            tile.source_path = io::image_path_utf8(disk_path);
#ifdef PSYCLES_USD_HAS_OIIO
            if (auto in = open_stage_image(disk_path, diagnostics)) {
                const auto &spec = in->spec();
                if (spec.width > 0 && spec.height > 0) {
                    tile.width = static_cast<std::uint32_t>(spec.width);
                    tile.height = static_cast<std::uint32_t>(spec.height);
                }
            }
#endif
            if (!tile.width || !tile.height) {
                tile.load_failed = true;
                diagnostics.push_back("Unable to read UDIM tile metadata " + tile.source_path);
            } else if (limit && std::max(tile.width, tile.height) > limit) {
                auto resized = load_image_for_stage(disk_path, cs, limit, diagnostics);
                if (!resized || !resized->width || !resized->height) {
                    diagnostics.push_back("Unable to limit UDIM resolution for " + tile.source_path);
                    return std::nullopt;
                }
                tile.width = resized->width;
                tile.height = resized->height;
                tile.encoded_data = std::move(resized->encoded_data);
            }
            desc.width = std::max(desc.width, tile.width);
            desc.height = std::max(desc.height, tile.height);
            tiles.emplace_back(std::move(tile));
        }
        if (tiles.empty()) {
            diagnostics.push_back("No tiles found for UDIM image '" + io::image_path_utf8(pattern) + "'");
            desc.load_failed = true;
            desc.udim.reset();
        } else {
            std::sort(tiles.begin(), tiles.end(), [](const auto &a, const auto &b) {
                return a.tile_id < b.tile_id;
            });
        }
        return desc;
    }
};

[[nodiscard]] std::vector<std::string> split_filter_tokens(
    std::string_view spec) {
    std::vector<std::string> tokens;
    std::size_t pos = 0u;
    while (pos < spec.size()) {
        const std::size_t sep = spec.find_first_of(",; ", pos);
        const std::string_view part =
            (sep == std::string_view::npos) ? spec.substr(pos)
                                            : spec.substr(pos, sep - pos);
        if (!part.empty()) {
            std::string normalized{part};
            while (!normalized.empty() && normalized.front() == '/') {
                normalized.erase(normalized.begin());
            }
            if (const auto slash = normalized.rfind('/');
                slash != std::string::npos) {
                normalized = normalized.substr(slash + 1u);
            }
            if (!normalized.empty()) {
                tokens.push_back(std::move(normalized));
            }
        }
        if (sep == std::string_view::npos) {
            break;
        }
        pos = sep + 1u;
    }
    return tokens;
}

[[nodiscard]] bool element_tokens_allow_prim(
    const std::vector<std::string> &filter_tokens,
    const pxr::UsdPrim &prim) {
    if (filter_tokens.empty()) {
        return true;
    }
    const std::string pstr = prim.GetPath().GetString();
    const std::string name = prim.GetName().GetString();
    for (const auto &tok : filter_tokens) {
        if (name == tok) {
            return true;
        }
        if (pstr == "/" + tok ||
            pstr.starts_with("/" + tok + "/") ||
            pstr.find("/" + tok + "/") != std::string::npos ||
            pstr.ends_with("/" + tok)) {
            return true;
        }
    }
    return false;
}

[[nodiscard]] bool is_dome_light(const pxr::UsdPrim &prim) {
    static const pxr::TfToken family{"DomeLight"};
    return prim.IsInFamily(family);
}

[[nodiscard]] bool selected_stage_prim(
    const std::vector<std::string> &filter_tokens,
    pxr::UsdPrimRange::iterator &it) {
    if (filter_tokens.empty()) {
        return true;
    }
    const pxr::UsdPrim prim = *it;
    if (element_tokens_allow_prim(filter_tokens, prim) ||
        prim.IsA<pxr::UsdGeomCamera>() || is_dome_light(prim) ||
        prim.IsA<pxr::UsdLuxRectLight>() || prim.IsA<pxr::UsdLuxDiskLight>() ||
        prim.IsA<pxr::UsdLuxCylinderLight>() ||
        prim.IsA<pxr::UsdLuxSphereLight>() || prim.IsA<pxr::UsdLuxDistantLight>()) {
        return true;
    }
    // Ancestors of selected elements, cameras or lights can have arbitrary names.
    // Only skip subtrees whose prototypes or fields belong to the excluded prim.
    if (prim.IsA<pxr::UsdGeomPointInstancer>() || prim.IsA<pxr::UsdVolVolume>()) {
        it.PruneChildren();
    }
    return false;
}

[[nodiscard]] bool invert_mat4(const Mat4f &m, Mat4f &out_inv) noexcept {
    // Gauss-Jordan 4x4 inversion on column-major Mat4f.
    float aug[4][8]{};
    for (int r = 0; r < 4; ++r) {
        for (int c = 0; c < 4; ++c) {
            aug[r][c] = m.elements[static_cast<std::size_t>(c * 4 + r)];
        }
        aug[r][4 + r] = 1.0f;
    }
    for (int col = 0; col < 4; ++col) {
        int piv = col;
        float best = std::abs(aug[col][col]);
        for (int r = col + 1; r < 4; ++r) {
            const float v = std::abs(aug[r][col]);
            if (v > best) {
                best = v;
                piv = r;
            }
        }
        if (best <= 1.0e-12f) {
            return false;
        }
        if (piv != col) {
            for (int j = 0; j < 8; ++j) {
                std::swap(aug[col][j], aug[piv][j]);
            }
        }
        const float inv_diag = 1.0f / aug[col][col];
        for (int j = 0; j < 8; ++j) {
            aug[col][j] *= inv_diag;
        }
        for (int r = 0; r < 4; ++r) {
            if (r == col) {
                continue;
            }
            const float factor = aug[r][col];
            if (factor != 0.0f) {
                for (int j = 0; j < 8; ++j) {
                    aug[r][j] -= factor * aug[col][j];
                }
            }
        }
    }
    for (int r = 0; r < 4; ++r) {
        for (int c = 0; c < 4; ++c) {
            out_inv.elements[static_cast<std::size_t>(c * 4 + r)] = aug[r][4 + c];
        }
    }
    return true;
}

struct DomeLightRecord {
    std::string name;
    std::string prim_path;
    Vec3f color{1.0f, 1.0f, 1.0f};
    float strength{1.0f};
    std::optional<ImageId> image;
    bool is_srgb{false};
    Vec3f rotation_rad{0.0f, 0.0f, 0.0f};
    std::optional<int> cam_vis;
    contract::WorldLightSettings lighting;
    bool excludes_root{false};

    [[nodiscard]] bool camera_visible() const noexcept {
        return cam_vis.value_or(1) != 0;
    }
};

struct MeshBucket {
    std::string name;
    std::string first_prim_path;
    std::size_t prim_count{0u};
    TriangleMeshDesc mesh;
    std::map<MaterialId, std::uint32_t> slot_lookup;
    std::uint32_t visibility_mask{contract::all_ray_visibility};
    bool is_caustics_caster{false};
    bool is_caustics_receiver{false};
    bool has_normals{false};
    bool has_uvs{false};
    bool has_ptex_face_id{false};
    bool has_ptex_uv{false};
};

struct MergeBucketKey {
    std::uint32_t light_group{};
    std::int32_t cx{};
    std::int32_t cy{};
    std::int32_t cz{};
    std::uint32_t visibility_mask{contract::all_ray_visibility};
    bool is_caustics_caster{false};
    bool is_caustics_receiver{false};
    bool has_normals{};
    bool has_uvs{};
    bool has_ptex_face_id{};
    bool has_ptex_uv{};

    [[nodiscard]] auto operator<=>(const MergeBucketKey &) const = default;
};

struct ProtoBucket {
    TriangleMeshDesc mesh;
    std::vector<MaterialId> default_material_slots;
    bool has_normals{false};
    bool has_uvs{false};
    bool has_ptex_face_id{false};
    bool has_ptex_uv{false};
};

struct ProtoSubSlot {
    std::size_t bucket_idx{};
    std::uint32_t slot_idx{};
    std::uint32_t slot_count{};
    std::uint64_t tri_count{};
};

struct ProtoInstanceRec {
    std::string inst_root_path;
    Mat4f world_core;
    std::uint32_t visibility_mask{contract::all_ray_visibility};
    bool is_caustics_caster{false};
    bool is_caustics_receiver{false};
    std::unordered_map<
        std::size_t,
        std::unordered_map<std::uint32_t, MaterialId>>
        bucket_slot_overrides;
};

struct ProtoGroup {
    std::string proto_key;
    std::vector<ProtoBucket> buckets;
    std::unordered_map<std::string, ProtoSubSlot> sub_mesh_slots;
    std::vector<ProtoInstanceRec> instances;
    std::unordered_map<std::string, std::size_t> instance_index_by_path;
};

inline void sig_append_u8(std::string &out, std::uint8_t v) {
    out.push_back(static_cast<char>(v));
}

template <typename T>
inline void sig_append_pod(std::string &out, const T &v) {
    out.append(reinterpret_cast<const char *>(&v), sizeof(T));
}

inline void sig_append_f32(std::string &out, float f) {
    if (f == 0.0f) {
        f = 0.0f;
    }
    const auto bits = std::bit_cast<std::uint32_t>(f);
    sig_append_pod(out, bits);
}

inline void sig_append_str(std::string &out, std::string_view sv) {
    const auto n = static_cast<std::uint64_t>(sv.size());
    sig_append_pod(out, n);
    out.append(sv.data(), sv.size());
}

inline void sig_append_socket_value(std::string &out, const SocketValue &sv) {
    sig_append_u8(out, static_cast<std::uint8_t>(sv.type));
    sig_append_u8(out, static_cast<std::uint8_t>(sv.value.index()));
    std::visit(
        [&](const auto &v) {
            using T = std::decay_t<decltype(v)>;
            if constexpr (std::is_same_v<T, bool>) {
                sig_append_u8(out, v ? 1u : 0u);
            } else if constexpr (std::is_same_v<T, std::int64_t> ||
                                 std::is_same_v<T, std::uint64_t>) {
                sig_append_pod(out, v);
            } else if constexpr (std::is_same_v<T, float>) {
                sig_append_f32(out, v);
            } else if constexpr (std::is_same_v<T, Vec2f>) {
                sig_append_f32(out, v.x);
                sig_append_f32(out, v.y);
            } else if constexpr (std::is_same_v<T, Vec3f>) {
                sig_append_f32(out, v.x);
                sig_append_f32(out, v.y);
                sig_append_f32(out, v.z);
            } else if constexpr (std::is_same_v<T, Vec4f>) {
                sig_append_f32(out, v.x);
                sig_append_f32(out, v.y);
                sig_append_f32(out, v.z);
                sig_append_f32(out, v.w);
            } else if constexpr (std::is_same_v<T, Mat4f>) {
                for (float e : v.elements) {
                    sig_append_f32(out, e);
                }
            } else if constexpr (std::is_same_v<T, std::string>) {
                sig_append_str(out, v);
            }
        },
        sv.value);
}

[[nodiscard]] std::string canonical_material_signature(const MaterialDesc &mat) {
    std::string sig;
    sig.reserve(512u);

    sig_append_u8(sig, mat.use_transparent_shadow ? 1u : 0u);
    sig_append_u8(sig, mat.use_bump_map_correction ? 1u : 0u);
    sig_append_u8(sig, static_cast<std::uint8_t>(mat.emission_sampling));
    sig_append_u8(sig, static_cast<std::uint8_t>(mat.volume_sampling));
    sig_append_u8(sig, static_cast<std::uint8_t>(mat.volume_interpolation));
    sig_append_u8(sig, static_cast<std::uint8_t>(mat.displacement_method));
    sig_append_f32(sig, mat.dispersion_abbe);
    if (mat.cycles_compat) {
        sig_append_u8(sig, 1u);
        sig_append_u8(sig, mat.cycles_compat->shader_index ? 1u : 0u);
        if (mat.cycles_compat->shader_index) {
            sig_append_pod(sig, *mat.cycles_compat->shader_index);
        }
        sig_append_pod(sig, mat.cycles_compat->pass_id);
    } else {
        sig_append_u8(sig, 0u);
    }

    constexpr std::array<ShaderDomain, 4u> kDomains{
        ShaderDomain::surface,
        ShaderDomain::volume,
        ShaderDomain::surface_normal,
        ShaderDomain::displacement};
    std::unordered_map<std::uint32_t, std::uint32_t> id_map;
    std::vector<const ShaderNode *> order;

    auto visit = [&](auto &self, NodeId nid) -> std::uint32_t {
        if (const auto it = id_map.find(nid.value); it != id_map.end()) {
            return it->second;
        }
        const auto dense = static_cast<std::uint32_t>(order.size());
        id_map.emplace(nid.value, dense);
        const ShaderNode *node = mat.shader.find(nid);
        order.push_back(node);
        if (node != nullptr) {
            for (const auto &[in_name, binding] : node->inputs) {
                static_cast<void>(in_name);
                if (binding.source) {
                    static_cast<void>(self(self, binding.source->node));
                }
            }
        }
        return dense;
    };

    for (const ShaderDomain dom : kDomains) {
        if (const auto &root = mat.shader.root(dom)) {
            sig_append_u8(sig, 1u);
            const auto mapped = visit(visit, root->node);
            sig_append_pod(sig, mapped);
            sig_append_str(sig, root->socket);
        } else {
            sig_append_u8(sig, 0u);
        }
    }

    const auto node_count = static_cast<std::uint32_t>(order.size());
    sig_append_pod(sig, node_count);
    for (const ShaderNode *node : order) {
        if (node == nullptr) {
            sig_append_u8(sig, 0u);
            continue;
        }
        sig_append_u8(sig, 1u);
        sig_append_str(sig, node->type);
        if (node->blender_compat) {
            sig_append_u8(sig, 1u);
            sig_append_u8(sig, static_cast<std::uint8_t>(node->blender_compat->origin));
        } else {
            sig_append_u8(sig, 0u);
        }

        const auto prop_count = static_cast<std::uint32_t>(node->properties.size());
        sig_append_pod(sig, prop_count);
        for (const auto &[pname, pval] : node->properties) {
            sig_append_str(sig, pname);
            sig_append_socket_value(sig, pval);
        }

        const auto in_count = static_cast<std::uint32_t>(node->inputs.size());
        sig_append_pod(sig, in_count);
        for (const auto &[iname, binding] : node->inputs) {
            sig_append_str(sig, iname);
            if (binding.source) {
                sig_append_u8(sig, 1u);
                sig_append_pod(sig, id_map.at(binding.source->node.value));
                sig_append_str(sig, binding.source->socket);
            } else {
                sig_append_u8(sig, 0u);
            }
            if (binding.value) {
                sig_append_u8(sig, 1u);
                sig_append_socket_value(sig, *binding.value);
            } else {
                sig_append_u8(sig, 0u);
            }
        }
    }
    return sig;
}

// Only declared material inputs can be overridden by mesh primvars.
// Both extraction paths use the same value resolution and sorted signature.
template<class Apply>
void read_mesh_overrides(
    const UsdSample &sample,
    const pxr::UsdPrim &mesh_prim,
    const std::filesystem::path &stage_dir,
    const UsdShaderNetwork &net,
    std::string &override_sig,
    UsdLoadProfile &profile,
    Apply &&apply) {
    const auto timer = profile.measure(profile.overrides);
    pxr::UsdGeomPrimvarsAPI pv_api(mesh_prim);
    std::vector<std::pair<std::string, std::string>> sig_parts;
    for (const auto &pv : pv_api.GetPrimvars()) {
        if (!pv || !pv.HasAuthoredValue()) { continue; }
        const std::string base = pv.GetPrimvarName().GetString();
        if (!net.material_inputs.contains(base)) {
            continue;
        }
        pxr::VtValue val;
        if (!sample.primvar(pv, &val, false) || val.IsEmpty()) {
            continue;
        }
        if (auto sv = vt_to_usd_shader_value(val, pv.GetAttr(), sample, stage_dir)) {
            sig_parts.emplace_back(
                base, std::to_string(sv->index()) + ":" + signature_of_value(*sv));
            UsdShaderInput ov;
            ov.value = std::move(sv);
            apply(base, std::move(ov));
        }
    }
    if (profile.active) { profile.overridden_inputs += sig_parts.size(); }
    std::sort(sig_parts.begin(), sig_parts.end());
    for (const auto &[k, v] : sig_parts) {
        override_sig.push_back('|');
        override_sig.append(k);
        override_sig.push_back('=');
        override_sig.append(std::to_string(v.size()));
        override_sig.push_back(':');
        override_sig.append(v);
    }
}

struct MdlWrapperParsed {
    std::string shader_id;
    std::map<std::string, UsdShaderInput, std::less<>> inputs;
};

[[nodiscard]] std::string trim_ascii(std::string_view sv) {
    while (!sv.empty() && std::isspace(static_cast<unsigned char>(sv.front()))) {
        sv.remove_prefix(1u);
    }
    while (!sv.empty() && std::isspace(static_cast<unsigned char>(sv.back()))) {
        sv.remove_suffix(1u);
    }
    return std::string{sv};
}

[[nodiscard]] std::string canonical_mdl_shader_id(
    std::string_view asset_or_name,
    std::string_view sub_id) {
    if (!sub_id.empty()) {
        std::string_view sub_base = sub_id;
        if (const auto paren = sub_base.find('('); paren != std::string_view::npos) {
            sub_base = sub_base.substr(0u, paren);
        }
        while (!sub_base.empty() &&
               (sub_base.back() == ' ' || sub_base.back() == '\t' || sub_base.back() == '\r')) {
            sub_base.remove_suffix(1u);
        }
        while (!sub_base.empty() &&
               (sub_base.front() == ' ' || sub_base.front() == '\t')) {
            sub_base.remove_prefix(1u);
        }
        if (sub_base == "OmniSurfacePresets") return "OmniSurface";
        if (sub_base.starts_with("Omni")) return std::string{sub_base};
    }
    const auto slash = asset_or_name.find_last_of("/\\");
    std::string_view base =
        slash == std::string_view::npos ? asset_or_name : asset_or_name.substr(slash + 1u);
    if (const auto dot = base.rfind('.'); dot != std::string_view::npos) {
        base = base.substr(0u, dot);
    }
    if (base == "OmniPBR") return "OmniPBR";
    if (base == "OmniGlass_Opacity") return "OmniGlass_Opacity";
    if (base == "OmniGlass") return "OmniGlass";
    if (base == "OmniSurface" || base == "OmniSurfacePresets") return "OmniSurface";
    if (base == "OmniProject_Environment") return "OmniProject_Environment";
    if (!sub_id.empty()) return std::string{sub_id};
    return std::string{base};
}

[[nodiscard]] bool is_supported_mdl_shader_id(std::string_view sid) noexcept {
    return sid == "OmniPBR" || sid == "OmniGlass" || sid == "OmniGlass_Opacity" ||
           sid == "OmniSurface" || sid.starts_with("OmniSurface_") ||
           sid == "OmniProject_Environment" ||
           sid == "OmniProject_Environment_SuperResolution";
}

[[nodiscard]] bool parse_mdl_number(std::string_view tok, float &out_val) {
    std::string s = trim_ascii(tok);
    if (s.ends_with(')') && (s.starts_with("float(") || s.starts_with("int("))) {
        const auto i = s.find('(') + 1u;
        s = trim_ascii(std::string_view{s}.substr(i, s.size() - i - 1u));
    }
    if (s.empty()) return false;
    if (s.back() == 'f' || s.back() == 'F') s.pop_back();
    if (s.empty()) return false;
    char *end = nullptr;
    const float v = std::strtof(s.c_str(), &end);
    if (end != s.c_str() + s.size() || !std::isfinite(v)) return false;
    out_val = v;
    return true;
}

// Select the exported preset named by info:mdl:sourceAsset:subIdentifier.
// Parse only direct instances. An '=' in a full material's parameter list
// is a default argument, not a wrapper definition.
[[nodiscard]] std::size_t mdl_wrapper_assignment(
    std::string_view text, std::string_view name) {
    constexpr std::string_view spaces = " \t\r\n";
    constexpr std::string_view start = "export material";
    std::size_t cursor = 0u;
    while ((cursor = text.find(start, cursor)) != std::string_view::npos) {
        cursor += start.size();
        const auto open = text.find('(', cursor);
        if (open == std::string_view::npos) break;
        if (!name.empty() && trim_ascii(text.substr(cursor, open - cursor)) != name) continue;
        const auto close = text.find(')', open + 1u);
        if (close == std::string_view::npos) break;
        const auto args = trim_ascii(text.substr(open + 1u, close - open - 1u));
        if (!args.empty() && args != "*") continue;
        const auto assignment = text.find_first_not_of(spaces, close + 1u);
        if (assignment != std::string_view::npos && text[assignment] == '=') return assignment;
    }
    return std::string_view::npos;
}

[[nodiscard]] bool parse_mdl_wrapper_file(
    const std::filesystem::path &mdl_path, std::string_view sub_id,
    MdlWrapperParsed &parsed_out) {
    std::error_code ec;
    const auto fsize = std::filesystem::file_size(mdl_path, ec);
    const auto mtime = std::filesystem::last_write_time(mdl_path, ec);
    if (ec || fsize == 0u || fsize > 4u * 1024u * 1024u) {
        return false;
    }
    const auto requested = trim_ascii(sub_id.substr(0u, sub_id.find('(')));
    const auto sep = requested.rfind("::");
    const auto name = requested.substr(sep == std::string::npos ? 0u : sep + 2u);
    const std::string cache_key = io::image_path_utf8(mdl_path.lexically_normal()) +
                                  '\0' + name;
    struct MdlCacheEntry {
        std::uintmax_t size{};
        std::filesystem::file_time_type mtime{};
        bool ok{false};
        MdlWrapperParsed data;
    };
    static std::mutex cache_mu;
    static std::unordered_map<std::string, MdlCacheEntry> cache;
    {
        std::lock_guard lock(cache_mu);
        if (const auto it = cache.find(cache_key);
            it != cache.end() && it->second.size == fsize && it->second.mtime == mtime) {
            parsed_out = it->second.data;
            return it->second.ok;
        }
    }

    MdlWrapperParsed parsed;
    bool ok = false;
    std::ifstream ifs(mdl_path, std::ios::binary);
    if (ifs) {
        std::string raw((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
        std::string clean;
        clean.reserve(raw.size());
        bool in_str = false;
        for (std::size_t i = 0u; i < raw.size(); ++i) {
            const char c = raw[i];
            if (in_str) {
                clean.push_back(c);
                if (c == '\\' && i + 1u < raw.size()) {
                    clean.push_back(raw[++i]);
                } else if (c == '"') {
                    in_str = false;
                }
                continue;
            }
            if (c == '"') {
                in_str = true;
                clean.push_back(c);
                continue;
            }
            if (c == '/' && i + 1u < raw.size() && raw[i + 1u] == '*') {
                i += 2u;
                while (i + 1u < raw.size() && !(raw[i] == '*' && raw[i + 1u] == '/')) ++i;
                ++i;
                clean.push_back(' ');
                continue;
            }
            if (c == '/' && i + 1u < raw.size() && raw[i + 1u] == '/') {
                while (i < raw.size() && raw[i] != '\n') ++i;
                clean.push_back('\n');
                continue;
            }
            clean.push_back(c);
        }

        if ((name.empty() || name.starts_with("OmniProject_Environment")) &&
            clean.find("export material OmniProject_Environment") != std::string::npos) {
            parsed.shader_id = "OmniProject_Environment";
            ok = true;
        } else if (const auto eq_pos = mdl_wrapper_assignment(clean, name);
                   eq_pos != std::string::npos) {
            const auto open_p = clean.find('(', eq_pos + 1u);
            if (open_p != std::string::npos) {
                std::string callee = trim_ascii(std::string_view{clean}.substr(eq_pos + 1u, open_p - eq_pos - 1u));
                if (callee.starts_with("::")) callee.erase(0u, 2u);
                if (const auto sep = callee.rfind("::"); sep != std::string::npos) {
                    callee = callee.substr(sep + 2u);
                }
                parsed.shader_id = canonical_mdl_shader_id(callee, callee);
                int depth = 1;
                std::size_t close_p = open_p + 1u;
                in_str = false;
                for (; close_p < clean.size() && depth > 0; ++close_p) {
                    const char ch = clean[close_p];
                    if (in_str) {
                        if (ch == '\\' && close_p + 1u < clean.size()) ++close_p;
                        else if (ch == '"') in_str = false;
                        continue;
                    }
                    if (ch == '"') in_str = true;
                    else if (ch == '(') ++depth;
                    else if (ch == ')') --depth;
                }
                if (depth == 0 && close_p > open_p + 1u) {
                    const std::string_view body{clean.data() + open_p + 1u, close_p - open_p - 2u};
                    std::size_t start = 0u;
                    int d = 0;
                    in_str = false;
                    auto handle_entry = [&](std::string_view entry) {
                        const auto colon = entry.find(':');
                        if (colon == std::string_view::npos) return;
                        const std::string key = trim_ascii(entry.substr(0u, colon));
                        const std::string val_s = trim_ascii(entry.substr(colon + 1u));
                        if (key.empty() || val_s.empty()) return;
                        if (val_s == "true") {
                            parsed.inputs.insert_or_assign(key, UsdShaderInput{.value = true});
                        } else if (val_s == "false") {
                            parsed.inputs.insert_or_assign(key, UsdShaderInput{.value = false});
                        } else if (val_s.starts_with("texture_2d")) {
                            const auto q0 = val_s.find('"');
                            const auto q1 = (q0 != std::string::npos) ? val_s.find('"', q0 + 1u) : std::string::npos;
                            if (q0 != std::string::npos && q1 != std::string::npos && q1 > q0 + 1u) {
                                std::string rel = normalize_udim_token(val_s.substr(q0 + 1u, q1 - q0 - 1u));
                                auto p = io::image_path_from_utf8(rel);
                                if (p.is_relative()) p = mdl_path.parent_path() / p;
                                p = p.lexically_normal();
                                if (!is_apple_double(p)) {
                                    parsed.inputs.insert_or_assign(key, UsdShaderInput{
                                        .value = UsdShaderAsset{.path = io::image_path_utf8(p)}});
                                    if (val_s.find("gamma_srgb", q1) != std::string::npos) {
                                        parsed.inputs.insert_or_assign(
                                            key + "__colorspace", UsdShaderInput{.value = std::string{"srgb"}});
                                    } else if (val_s.find("gamma_linear", q1) != std::string::npos) {
                                        parsed.inputs.insert_or_assign(
                                            key + "__colorspace", UsdShaderInput{.value = std::string{"raw"}});
                                    }
                                }
                            }
                        } else if (val_s.starts_with("color") || val_s.starts_with("float3") ||
                                   val_s.starts_with("float2")) {
                            const bool is_v2 = val_s.starts_with("float2");
                            const auto p0 = val_s.find('(');
                            const auto p1 = val_s.rfind(')');
                            if (p0 != std::string::npos && p1 != std::string::npos && p1 > p0) {
                                const std::string_view inner{val_s.data() + p0 + 1u, p1 - p0 - 1u};
                                std::vector<float> nums;
                                std::size_t s0 = 0u;
                                while (s0 <= inner.size()) {
                                    const auto cm = inner.find(',', s0);
                                    float f = 0.f;
                                    if (parse_mdl_number(inner.substr(s0, cm == std::string_view::npos ? inner.size() - s0 : cm - s0), f)) {
                                        nums.push_back(f);
                                    }
                                    if (cm == std::string_view::npos) break;
                                    s0 = cm + 1u;
                                }
                                if (is_v2 && !nums.empty()) {
                                    parsed.inputs.insert_or_assign(key, UsdShaderInput{
                                        .value = Vec2f{nums[0], nums.size() > 1u ? nums[1] : nums[0]}});
                                } else if (!is_v2 && !nums.empty()) {
                                    parsed.inputs.insert_or_assign(key, UsdShaderInput{
                                        .value = Vec3f{nums[0],
                                                       nums.size() > 1u ? nums[1] : nums[0],
                                                       nums.size() > 2u ? nums[2] : nums[0]}});
                                }
                            }
                        } else {
                            float f = 0.f;
                            if (parse_mdl_number(val_s, f)) {
                                const bool has_dot = val_s.find('.') != std::string::npos ||
                                                     val_s.find('e') != std::string::npos ||
                                                     val_s.find('E') != std::string::npos ||
                                                     val_s.find('f') != std::string::npos ||
                                                     val_s.find('F') != std::string::npos;
                                if (!has_dot) {
                                    parsed.inputs.insert_or_assign(
                                        key, UsdShaderInput{.value = static_cast<std::int64_t>(f)});
                                } else {
                                    parsed.inputs.insert_or_assign(key, UsdShaderInput{.value = f});
                                }
                            } else {
                                parsed.inputs.insert_or_assign(key, UsdShaderInput{.value = val_s});
                            }
                        }
                    };
                    for (std::size_t idx = 0u; idx < body.size(); ++idx) {
                        const char ch = body[idx];
                        if (in_str) {
                            if (ch == '\\' && idx + 1u < body.size()) ++idx;
                            else if (ch == '"') in_str = false;
                            continue;
                        }
                        if (ch == '"') in_str = true;
                        else if (ch == '(') ++d;
                        else if (ch == ')') --d;
                        else if (ch == ',' && d == 0) {
                            handle_entry(body.substr(start, idx - start));
                            start = idx + 1u;
                        }
                    }
                    if (start < body.size()) handle_entry(body.substr(start));
                    ok = !parsed.shader_id.empty();
                }
            }
        }
    }

    {
        std::lock_guard lock(cache_mu);
        cache.insert_or_assign(cache_key, MdlCacheEntry{fsize, mtime, ok, parsed});
    }
    parsed_out = std::move(parsed);
    return ok;
}

[[nodiscard]] std::string decode_xml_entities(std::string_view sv) {
    std::string out;
    out.reserve(sv.size());
    for (std::size_t i = 0u; i < sv.size(); ++i) {
        if (sv[i] == '&') {
            if (sv.substr(i).starts_with("&lt;")) { out.push_back('<'); i += 3u; continue; }
            if (sv.substr(i).starts_with("&gt;")) { out.push_back('>'); i += 3u; continue; }
            if (sv.substr(i).starts_with("&amp;")) { out.push_back('&'); i += 4u; continue; }
            if (sv.substr(i).starts_with("&quot;")) { out.push_back('"'); i += 5u; continue; }
            if (sv.substr(i).starts_with("&apos;")) { out.push_back('\''); i += 5u; continue; }
        }
        out.push_back(sv[i]);
    }
    return out;
}

[[nodiscard]] std::optional<UsdShaderValue> parse_mtlx_typed_value(
    std::string_view type,
    std::string_view val_raw,
    const std::filesystem::path &mtlx_dir) {
    const std::string val = trim_ascii(val_raw);
    if (type == "filename") {
        std::string p_str = normalize_udim_token(val);
        auto p = io::image_path_from_utf8(p_str);
        if (p.is_relative()) p = mtlx_dir / p;
        p = p.lexically_normal();
        if (is_apple_double(p)) return std::nullopt;
        return UsdShaderAsset{.path = io::image_path_utf8(p)};
    }
    if (type == "string") return val;
    if (type == "boolean") return (val == "true" || val == "1");
    if (type == "integer") {
        std::int64_t iv = 0;
        const auto [ptr, err] = std::from_chars(val.data(), val.data() + val.size(), iv);
        if (err == std::errc{} && ptr == val.data() + val.size()) return iv;
        return std::nullopt;
    }
    auto parse_floats = [&]() {
        std::vector<float> nums;
        std::size_t pos = 0u;
        while (pos <= val.size()) {
            const auto cm = val.find(',', pos);
            const std::string tok = trim_ascii(std::string_view{val}.substr(
                pos, cm == std::string_view::npos ? val.size() - pos : cm - pos));
            float fv = 0.f;
            if (!tok.empty()) {
                char *end = nullptr;
                fv = std::strtof(tok.c_str(), &end);
                if (end == tok.c_str() + tok.size() && std::isfinite(fv)) {
                    nums.push_back(fv);
                }
            }
            if (cm == std::string_view::npos) break;
            pos = cm + 1u;
        }
        return nums;
    };
    if (type == "float") {
        const auto nums = parse_floats();
        if (!nums.empty()) return nums[0];
        return std::nullopt;
    }
    if (type == "vector2") {
        const auto nums = parse_floats();
        if (!nums.empty()) return Vec2f{nums[0], nums.size() > 1u ? nums[1] : nums[0]};
        return std::nullopt;
    }
    if (type == "color3" || type == "vector3") {
        const auto nums = parse_floats();
        if (!nums.empty()) {
            return Vec3f{nums[0],
                         nums.size() > 1u ? nums[1] : nums[0],
                         nums.size() > 2u ? nums[2] : nums[0]};
        }
        return std::nullopt;
    }
    if (type == "color4" || type == "vector4") {
        const auto nums = parse_floats();
        if (!nums.empty()) {
            return Vec4f{nums[0],
                         nums.size() > 1u ? nums[1] : nums[0],
                         nums.size() > 2u ? nums[2] : nums[0],
                         nums.size() > 3u ? nums[3] : 1.0f};
        }
        return std::nullopt;
    }
    return val;
}

[[nodiscard]] bool is_supported_mdl_value_shader_id(std::string_view sid) noexcept {
    return sid == "construct_color" || sid.starts_with("construct_color(") ||
           sid == "construct_float" || sid.starts_with("construct_float(") ||
           sid == "x(color)" || sid == "y(color)" || sid == "z(color)" ||
           sid == "x(float3)" || sid == "y(float3)" || sid == "z(float3)" ||
           sid == "file_texture" || sid.starts_with("file_texture(") ||
           sid == "triplanar_file_texture" || sid.starts_with("triplanar_file_texture(") ||
           sid == "blend_colors" || sid.starts_with("blend_colors(");
}

[[nodiscard]] bool is_supported_mtlx_or_usd_shader(std::string_view sid) noexcept {
    return sid == "UsdPreviewSurface" || sid == "UsdUVTexture" ||
           sid.starts_with("UsdPrimvarReader_") || sid == "UsdTransform2d" ||
           sid.starts_with("ND_") || sid == "open_pbr_surface" ||
           sid == "standard_surface" || sid == "osl_script" ||
           sid == "PxrDisneyBsdf" || sid == "PxrSurface" ||
           sid == "PxrVolume" || sid == "PxrColorCorrect" ||
           sid == "PxrBlend" || sid == "PxrToFloat3" ||
           sid == "PxrBump" || sid == "PxrPtexture" ||
           sid == "HwPtexTexture_1" || sid == "PxrDisplace" ||
           sid == "PxrDispTransform" || is_supported_mdl_shader_id(sid) ||
           is_supported_mdl_value_shader_id(sid);
}

[[nodiscard]] bool parse_mtlx_file(
    const std::filesystem::path &mtlx_path,
    std::string_view preferred_mat_name,
    UsdShaderNetwork &net,
    std::set<std::string> &unknown_shaders) {
    std::error_code ec;
    const auto fsize = std::filesystem::file_size(mtlx_path, ec);
    const auto mtime = std::filesystem::last_write_time(mtlx_path, ec);
    if (ec || fsize == 0u || fsize > 16u * 1024u * 1024u) return false;
    struct CachedMtlx {
        std::uintmax_t size{};
        std::filesystem::file_time_type mtime{};
        struct SurfaceMatRec {
            std::string name;
            std::string surface_node;
        };
        std::vector<SurfaceMatRec> surfacemats;
        std::vector<UsdShaderNode> nodes;
        std::vector<std::string> unknown_ids;
        bool ok{false};
    };
    const std::string cache_key = io::image_path_utf8(mtlx_path.lexically_normal());
    static std::mutex mtlx_mu;
    static std::unordered_map<std::string, CachedMtlx> mtlx_cache;
    CachedMtlx rec;
    bool hit = false;
    {
        std::lock_guard lock(mtlx_mu);
        if (const auto it = mtlx_cache.find(cache_key);
            it != mtlx_cache.end() && it->second.size == fsize && it->second.mtime == mtime) {
            rec = it->second;
            hit = true;
        }
    }
    if (!hit) {
        std::ifstream ifs(mtlx_path, std::ios::binary);
        if (!ifs) return false;
        const std::string xml((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
        const std::filesystem::path mtlx_dir = mtlx_path.parent_path();
        rec.size = fsize;
        rec.mtime = mtime;

        auto parse_attrs = [](std::string_view tag_text) {
            std::map<std::string, std::string, std::less<>> attrs;
            std::size_t pos = 0u;
            while (pos < tag_text.size() && !std::isspace(static_cast<unsigned char>(tag_text[pos]))) ++pos;
            while (pos < tag_text.size()) {
                while (pos < tag_text.size() && std::isspace(static_cast<unsigned char>(tag_text[pos]))) ++pos;
                if (pos >= tag_text.size() || tag_text[pos] == '/') break;
                const std::size_t ks = pos;
                while (pos < tag_text.size() && tag_text[pos] != '=' &&
                       !std::isspace(static_cast<unsigned char>(tag_text[pos]))) ++pos;
                const std::string key{tag_text.substr(ks, pos - ks)};
                while (pos < tag_text.size() && std::isspace(static_cast<unsigned char>(tag_text[pos]))) ++pos;
                if (pos >= tag_text.size() || tag_text[pos] != '=') break;
                ++pos;
                while (pos < tag_text.size() && std::isspace(static_cast<unsigned char>(tag_text[pos]))) ++pos;
                if (pos >= tag_text.size() || (tag_text[pos] != '"' && tag_text[pos] != '\'')) break;
                const char q = tag_text[pos++];
                const std::size_t vs = pos;
                while (pos < tag_text.size() && tag_text[pos] != q) ++pos;
                attrs.insert_or_assign(key, decode_xml_entities(tag_text.substr(vs, pos - vs)));
                if (pos < tag_text.size()) ++pos;
            }
            return attrs;
        };

        std::size_t pos = 0u;
        int depth = 0;
        std::optional<std::size_t> active_node;
        bool active_is_surfacemat = false;
        while (pos < xml.size()) {
            const auto lt = xml.find('<', pos);
            if (lt == std::string::npos) break;
            if (std::string_view{xml}.substr(lt).starts_with("<!--")) {
                const auto ce = xml.find("-->", lt + 4u);
                pos = (ce == std::string::npos) ? xml.size() : ce + 3u;
                continue;
            }
            if (std::string_view{xml}.substr(lt).starts_with("<?")) {
                const auto pe = xml.find("?>", lt + 2u);
                pos = (pe == std::string::npos) ? xml.size() : pe + 2u;
                continue;
            }
            char q = '\0';
            std::size_t gt = lt + 1u;
            for (; gt < xml.size(); ++gt) {
                if (q != '\0') {
                    if (xml[gt] == q) q = '\0';
                } else if (xml[gt] == '"' || xml[gt] == '\'') {
                    q = xml[gt];
                } else if (xml[gt] == '>') {
                    break;
                }
            }
            if (gt >= xml.size()) break;
            const std::string_view inside{xml.data() + lt + 1u, gt - lt - 1u};
            pos = gt + 1u;
            if (inside.empty()) continue;
            if (inside.front() == '/') {
                if (depth == 2) {
                    active_node.reset();
                    active_is_surfacemat = false;
                }
                if (depth > 0) --depth;
                continue;
            }
            const bool self_closing = !inside.empty() && inside.back() == '/';
            std::size_t te = 0u;
            while (te < inside.size() && !std::isspace(static_cast<unsigned char>(inside[te])) &&
                   inside[te] != '/') ++te;
            const std::string tag{inside.substr(0u, te)};
            const auto attrs = parse_attrs(inside);
            if (tag == "materialx") {
                if (!self_closing) ++depth;
                continue;
            }
            if (depth == 1) {
                if (tag == "surfacematerial") {
                    const auto nit = attrs.find("name");
                    rec.surfacemats.push_back({nit != attrs.end() ? nit->second : std::string{}, ""});
                    if (!self_closing) active_is_surfacemat = true;
                } else if (tag != "look" && tag != "nodedef" && tag != "nodegraph") {
                    const auto nit = attrs.find("name");
                    const auto tit = attrs.find("type");
                    const std::string nname = nit != attrs.end() ? nit->second : std::string{};
                    const std::string ntype = tit != attrs.end() ? tit->second : std::string{};
                    std::string sid;
                    if (tag == "open_pbr_surface" || tag == "standard_surface") {
                        sid = tag;
                    } else if (tag == "image") {
                        sid = ntype.empty() ? "ND_image_color3" : ("ND_image_" + ntype);
                    } else if ((tag == "multiply" || tag == "constant") &&
                               (ntype == "float" || ntype == "color3")) {
                        sid = "ND_" + tag + "_" + ntype;
                    } else if (tag == "geompropvalue") {
                        sid = ntype.empty() ? "ND_geompropvalue_vector2" : ("ND_geompropvalue_" + ntype);
                    } else {
                        sid = "ND_" + tag;
                    }
                    if (sid == "ND_normalmap" || sid == "ND_extract" || sid == "ND_invert" ||
                        sid == "ND_combine3" || sid == "ND_colorcorrect" || sid == "ND_remap" ||
                        sid == "ND_ramp4" || sid == "ND_heighttonormal" ||
                        sid == "ND_image_color3" || sid == "ND_image_color4" ||
                        sid == "ND_image_float" || sid == "ND_image_vector2" ||
                        sid == "ND_image_vector3" || sid == "ND_geompropvalue_vector2" ||
                        sid == "ND_geompropvalue_vector3" || sid == "ND_multiply_color3" ||
                        sid == "ND_multiply_float" ||
                        sid == "ND_mix_color3" || sid == "ND_constant_color3" ||
                        sid == "ND_constant_float" || sid == "open_pbr_surface" ||
                        sid == "standard_surface") {
                        // recognized
                    } else {
                        rec.unknown_ids.push_back(sid);
                    }
                    if (!nname.empty()) {
                        rec.nodes.push_back(UsdShaderNode{.name = nname, .shader_id = sid});
                        if (!self_closing) active_node = rec.nodes.size() - 1u;
                    }
                }
            } else if (depth == 2 && tag == "input") {
                const auto init = attrs.find("name");
                if (init != attrs.end()) {
                    if (active_is_surfacemat && init->second == "surfaceshader" &&
                        !rec.surfacemats.empty()) {
                        if (const auto nref = attrs.find("nodename"); nref != attrs.end()) {
                            rec.surfacemats.back().surface_node = nref->second;
                        }
                    } else if (active_node && *active_node < rec.nodes.size()) {
                        auto &node = rec.nodes[*active_node];
                        UsdShaderInput uin;
                        const auto tit = attrs.find("type");
                        const std::string itype = tit != attrs.end() ? tit->second : "string";
                        if (const auto nref = attrs.find("nodename"); nref != attrs.end()) {
                            const auto oit = attrs.find("output");
                            uin.connection = UsdShaderConnection{
                                .node = nref->second,
                                .output = oit != attrs.end() ? oit->second : "out"};
                        } else if (const auto iref = attrs.find("interfacename"); iref != attrs.end()) {
                            uin.connection = UsdShaderConnection{
                                .node = "__material__",
                                .output = iref->second};
                        } else if (const auto vit = attrs.find("value"); vit != attrs.end()) {
                            uin.value = parse_mtlx_typed_value(itype, vit->second, mtlx_dir);
                        }
                        node.inputs.insert_or_assign(init->second, std::move(uin));
                        if (init->second == "file") {
                            if (const auto cit = attrs.find("colorspace"); cit != attrs.end()) {
                                node.inputs.insert_or_assign(
                                    "colorspace", UsdShaderInput{.value = cit->second});
                            }
                        }
                    }
                }
            }
            if (!self_closing) ++depth;
        }
        rec.ok = !rec.nodes.empty() && !rec.surfacemats.empty();
        std::lock_guard lock(mtlx_mu);
        mtlx_cache.insert_or_assign(cache_key, rec);
    }

    if (!rec.ok) return false;
    std::string chosen_surface;
    for (const auto &sm : rec.surfacemats) {
        if (!sm.surface_node.empty() && sm.name == preferred_mat_name) {
            chosen_surface = sm.surface_node;
            break;
        }
    }
    if (chosen_surface.empty()) {
        for (const auto &sm : rec.surfacemats) {
            if (!sm.surface_node.empty()) {
                chosen_surface = sm.surface_node;
                break;
            }
        }
    }
    if (chosen_surface.empty()) return false;
    for (const auto &uid : rec.unknown_ids) unknown_shaders.insert(uid);
    for (auto node : rec.nodes) {
        net.nodes.push_back(std::move(node));
    }
    net.surface_output = UsdShaderConnection{.node = chosen_surface, .output = "out"};
    return true;
}

// Some exporters leave a typed output wired to an explicitly empty
// implementation. This is different from an unsupported, real shader.
// In permissive mode, recover only the affected PreviewSurface inputs.
// Keep authored values on those inputs, and preserve every other edge.
[[nodiscard]] bool recover_empty_preview_inputs(
    UsdShaderNetwork &net,
    const pxr::UsdStageRefPtr &stage,
    const UsdSample &sample,
    std::vector<std::string> &diagnostics) {
    static const pxr::TfToken asset_token{"info:sourceAsset"};
    static const pxr::TfToken implementation{"sourceAsset"};
    bool recovered = false;
    for (auto &node : net.nodes) {
        if (node.shader_id != "UsdPreviewSurface") continue;
        for (auto &[socket, input] : node.inputs) {
            if (!input.connection) continue;
            const auto &name = input.connection->node;
            if (name.empty() || name.front() != '/' || net.find_node(name)) continue;
            const pxr::UsdShadeShader shader{stage->GetPrimAtPath(pxr::SdfPath{name})};
            if (!shader || shader.GetImplementationSource() != implementation) continue;
            const auto attr = shader.GetPrim().GetAttribute(asset_token);
            pxr::SdfAssetPath asset;
            if (!attr || !attr.HasAuthoredValueOpinion() ||
                !sample.attribute(attr, &asset) || !asset.GetAssetPath().empty()) continue;
            diagnostics.emplace_back(
                "Material '" + net.material_name + "': empty sourceAsset at '" +
                name + "' for " + socket +
                (input.value ? ", using the authored input value" : ", using the socket default"));
            input.connection.reset();
            recovered = true;
        }
    }
    return recovered;
}

// usdMtlx exposes surface parameters as Material inputs. Values assigned
// there drive the connected Shader inputs even if the Shader has a local
// value. Upstream nodes instead live under the NodeGraphs child. Recreate
// that precedence on the per-material copy, never on the shared XML cache.
template<class Enqueue>
void compose_mtlx_inputs(const pxr::UsdShadeMaterial &mat,
                         const UsdSample &sample,
                         const std::filesystem::path &stage_dir,
                         UsdShaderNetwork &net,
                         const Enqueue &enqueue) {
    const auto root = mat.GetPrim();
    const auto graph = root.GetChild(pxr::TfToken{"NodeGraphs"});
    const auto graph_path = root.GetPath().AppendChild(pxr::TfToken{"NodeGraphs"});
    for (auto &node : net.nodes) {
        const bool surface = node.name == net.surface_output->node;
        const auto parent = surface ? root : graph;
        if (surface) {
            for (const auto &[key, input] : net.material_inputs) {
                if (!input.value && !input.connection) continue;
                // A node-graph connection replaces the generated interface.
                if (const auto it = node.inputs.find(key);
                    it != node.inputs.end() && it->second.connection) continue;
                node.inputs[key] = UsdShaderInput{
                    .value = {}, .connection = UsdShaderConnection{"__material__", key}};
            }
        }
        if (!parent || !pxr::SdfPath::IsValidIdentifier(node.name)) continue;
        const auto prim = parent.GetChild(pxr::TfToken{node.name});
        if (!prim || !prim.IsActive()) continue;
        for (const auto &attr : prim.GetAuthoredAttributes()) {
            const auto &name = attr.GetName().GetString();
            if (!name.starts_with("inputs:")) continue;
            const auto key = name.substr(7u);
            const bool rewired = attr.HasAuthoredConnections();
            const auto existing = node.inputs.find(key);
            if (!rewired && existing != node.inputs.end() &&
                (existing->second.connection || (surface && existing->second.value))) {
                continue;
            }
            UsdShaderInput input;
            if (rewired) {
                // The file-format plugin is absent. Connections to parsed
                // XML nodes have paths but no USD Shader prim to traverse.
                pxr::SdfPathVector paths;
                attr.GetConnections(&paths);
                if (paths.size() == 1u && paths.front().IsPropertyPath()) {
                    const auto &path = paths.front();
                    const auto owner = path.GetPrimPath();
                    const auto &socket = path.GetName();
                    if (owner.GetParentPath() == graph_path && socket.starts_with("outputs:") &&
                        net.find_node(owner.GetName())) {
                        input.connection = UsdShaderConnection{owner.GetName(), socket.substr(8u)};
                    } else if (owner == root.GetPath() && socket.starts_with("inputs:") &&
                               net.material_inputs.contains(socket.substr(7u))) {
                        input.connection = UsdShaderConnection{"__material__", socket.substr(7u)};
                    } else {
                        pxr::UsdShadeConnectableAPI source;
                        pxr::TfToken output;
                        pxr::UsdShadeAttributeType type{};
                        if (pxr::UsdShadeInput(attr).GetConnectedSource(&source, &output, &type)) {
                            input.connection = enqueue(source, output, type, &input.value);
                        }
                    }
                }
            }
            pxr::VtValue value;
            if (!input.value && sample.attribute(attr, &value) && !value.IsEmpty()) {
                input.value = vt_to_usd_shader_value(value, attr, sample, stage_dir);
            }
            if (input.connection || input.value) {
                node.inputs.insert_or_assign(key, std::move(input));
            } else if (rewired || attr.GetResolveInfo().ValueIsBlocked()) {
                node.inputs.erase(key);
            }
            if (key == "file") {
                const auto color_space = attr.GetColorSpace();
                if (!color_space.IsEmpty()) {
                    node.inputs["colorspace"] = UsdShaderInput{
                        .value = color_space.GetString(), .connection = {}};
                }
            }
        }
    }
}

[[nodiscard]] bool extract_usd_shader_network(
    const UsdSample &sample,
    const pxr::UsdShadeMaterial &mat,
    const pxr::UsdPrim *mesh_prim,
    const std::filesystem::path &stage_dir,
    UsdShaderNetwork &net,
    std::string &override_sig,
    std::set<std::string> &unknown_shaders,
    UsdLoadProfile &profile,
    bool *out_is_ri_surface = nullptr,
    UsdMaterialPurpose material_purpose = UsdMaterialPurpose::all) {
    const auto timer = profile.measure(profile.extraction);
    net.material_name = mat.GetPrim().GetPath().GetString();

    static const pxr::TfToken kRi("ri");
    static const pxr::TfToken kMdl("mdl");
    static const pxr::TfToken kMtlx("mtlx");
    static const pxr::TfToken kGlslfx("glslfx");

    auto get_surf = [&](const pxr::TfToken &ctx) {
        return ctx.IsEmpty() ? mat.GetSurfaceOutput() : mat.GetSurfaceOutput(ctx);
    };
    auto get_vol = [&](const pxr::TfToken &ctx) {
        return ctx.IsEmpty() ? mat.GetVolumeOutput() : mat.GetVolumeOutput(ctx);
    };
    const pxr::SdfPath mat_path = mat.GetPrim().GetPath();

    // Unwrap UsdShadeNodeGraph boundaries while preserving the root Material
    // prim so per-mesh primvars:* overrides stay connected to "__material__".
    auto resolve_source = [&](pxr::UsdShadeConnectableAPI src,
                              pxr::TfToken src_name,
                              pxr::UsdShadeAttributeType src_type,
                              std::optional<UsdShaderValue> *fallback_val = nullptr)
        -> std::optional<std::pair<pxr::UsdShadeConnectableAPI, pxr::TfToken>> {
        int guard = 0;
        while (src && src.GetPrim().GetPath() != mat_path &&
               !src.GetPrim().IsA<pxr::UsdShadeMaterial>() &&
               src.GetPrim().IsA<pxr::UsdShadeNodeGraph>() && guard++ < 16) {
            const pxr::UsdShadeNodeGraph ng(src.GetPrim());
            if (src_type == pxr::UsdShadeAttributeType::Output) {
                const auto ng_out = ng.GetOutput(src_name);
                if (!ng_out || !ng_out.GetConnectedSource(&src, &src_name, &src_type)) {
                    return std::nullopt;
                }
            } else {
                const auto ng_in = ng.GetInput(src_name);
                if (!ng_in) {
                    return std::nullopt;
                }
                pxr::UsdShadeConnectableAPI next_src;
                pxr::TfToken next_name;
                pxr::UsdShadeAttributeType next_type{};
                if (ng_in.GetConnectedSource(&next_src, &next_name, &next_type)) {
                    src = next_src;
                    src_name = next_name;
                    src_type = next_type;
                } else {
                    if (fallback_val != nullptr) {
                        pxr::VtValue val;
                        if (sample.attribute(ng_in.GetAttr(), &val) && !val.IsEmpty()) {
                            *fallback_val = vt_to_usd_shader_value(
                                val, ng_in.GetAttr(), sample, stage_dir);
                        }
                    }
                    return std::nullopt;
                }
            }
        }
        if (!src || guard >= 16) {
            return std::nullopt;
        }
        return std::make_pair(src, src_name);
    };

    auto inspect_mdl_shader = [&](const pxr::UsdShadeShader &shader,
                                  MdlWrapperParsed *parsed_opt) -> std::string {
        pxr::SdfAssetPath mdl_asset;
        if (!shader.GetSourceAsset(&mdl_asset, kMdl)) return {};
        pxr::TfToken sub_id;
        shader.GetSourceAssetSubIdentifier(&sub_id, kMdl);
        const auto mdl_attr = shader.GetPrim().GetAttribute(pxr::TfToken("info:mdl:sourceAsset"));
        const auto disk_p = resolve_shader_asset(mdl_asset, mdl_attr, sample, stage_dir);
        MdlWrapperParsed local_parsed;
        MdlWrapperParsed &dst = parsed_opt ? *parsed_opt : local_parsed;
        if (!disk_p.empty() && std::filesystem::exists(disk_p) &&
            parse_mdl_wrapper_file(disk_p, sub_id.GetString(), dst)) {
            if (!sub_id.IsEmpty() && sub_id.GetString().starts_with("OmniProject_Environment")) {
                dst.shader_id = sub_id.GetString();
            }
            return dst.shader_id;
        }
        return canonical_mdl_shader_id(mdl_asset.GetAssetPath(), sub_id.GetString());
    };

    bool is_ri_surface = false;
    pxr::UsdShadeOutput surf_out = get_surf(kRi);
    if (surf_out && surf_out.HasConnectedSource()) {
        is_ri_surface = true;
    } else {
        const auto terminal_shader = [&](const pxr::UsdShadeOutput &output) {
            pxr::UsdShadeConnectableAPI source;
            pxr::TfToken name;
            pxr::UsdShadeAttributeType type{};
            if (output && output.GetConnectedSource(&source, &name, &type)) {
                if (const auto resolved = resolve_source(source, name, type)) {
                    return pxr::UsdShadeShader(resolved->first.GetPrim());
                }
            }
            return pxr::UsdShadeShader{};
        };
        const bool preview = material_purpose == UsdMaterialPurpose::preview;
        const auto mdl_out = preview ? pxr::UsdShadeOutput{} : get_surf(kMdl);
        const auto mdl = terminal_shader(mdl_out);
        if (mdl && is_supported_mdl_shader_id(inspect_mdl_shader(mdl, nullptr))) {
            surf_out = mdl_out;
        } else {
            // A composed USD (including a flattened .mtlx reference) can expose
            // only outputs:mtlx:surface. Prefer a supported native terminal over
            // a universal preview without displacing RI or supported MDL.
            const auto mtlx_out = get_surf(kMtlx);
            const auto shader = terminal_shader(mtlx_out);
            pxr::TfToken id;
            if (!preview && shader && shader.GetShaderId(&id) &&
                (UsdMaterialFrontend::is_open_pbr_surface(id.GetString()) ||
                 UsdMaterialFrontend::is_standard_surface(id.GetString()))) {
                surf_out = mtlx_out;
            } else {
                surf_out = get_surf(pxr::TfToken{});
                if (!surf_out || !surf_out.HasConnectedSource()) {
                    surf_out = get_surf(kGlslfx);
                }
                if (!surf_out || !surf_out.HasConnectedSource()) {
                    // Preserve an unsupported terminal for strict diagnostics.
                    surf_out = (mdl_out && mdl_out.HasConnectedSource()) ? mdl_out : mtlx_out;
                }
            }
        }
    }
    if (out_is_ri_surface) {
        *out_is_ri_surface = is_ri_surface;
    }

    pxr::UsdShadeOutput vol_out = get_vol(kRi);
    if (!vol_out || !vol_out.HasConnectedSource()) {
        vol_out = get_vol(pxr::TfToken{});
    }

    auto get_disp = [&](const pxr::TfToken &ctx) {
        return ctx.IsEmpty() ? mat.GetDisplacementOutput()
                             : mat.GetDisplacementOutput(ctx);
    };
    pxr::UsdShadeOutput disp_out = get_disp(kRi);
    if (!disp_out || !disp_out.HasConnectedSource()) {
        disp_out = get_disp(pxr::TfToken{});
    }

    if ((!surf_out || !surf_out.HasConnectedSource()) &&
        (!vol_out || !vol_out.HasConnectedSource())) {
        // Fallback for referenced MaterialX (.mtlx) assets when OpenUSD lacks usdMtlx.
        const auto check_asset_arc = [&](const std::string &asset,
                                         const pxr::SdfLayerHandle &layer,
                                         const pxr::SdfPath &target) {
            if (!to_lower_ascii(asset).ends_with(".mtlx")) return false;
            std::filesystem::path mp = io::image_path_from_utf8(asset);
            if (mp.is_relative()) {
                const auto base = (layer && !layer->GetRealPath().empty())
                    ? io::image_path_from_utf8(layer->GetRealPath()).parent_path()
                    : stage_dir;
                mp = base / mp;
            }
            mp = mp.lexically_normal();
            if (!std::filesystem::exists(mp)) return false;
            const auto name = target.IsEmpty() ? mat.GetPrim().GetName().GetString() : target.GetName();
            return parse_mtlx_file(mp, name, net, unknown_shaders);
        };
        for (const auto &spec : mat.GetPrim().GetPrimStack()) {
            const auto try_arcs = [&](const auto &arcs) {
                for (const auto &arc : arcs.GetAppliedItems()) {
                    if (check_asset_arc(arc.GetAssetPath(), spec->GetLayer(), arc.GetPrimPath())) {
                        return true;
                    }
                }
                return false;
            };
            if (try_arcs(spec->GetReferenceList()) || try_arcs(spec->GetPayloadList())) break;
        }
        if (!net.surface_output) return false;
    }

    std::vector<pxr::UsdPrim> worklist;
    std::unordered_set<std::string> visited_paths;
    auto enqueue_source = [&](const pxr::UsdShadeConnectableAPI &raw_src,
                              const pxr::TfToken &raw_name,
                              pxr::UsdShadeAttributeType raw_type,
                              std::optional<UsdShaderValue> *fallback_val = nullptr)
        -> std::optional<UsdShaderConnection> {
        const auto resolved = resolve_source(raw_src, raw_name, raw_type, fallback_val);
        if (!resolved) {
            return std::nullopt;
        }
        const auto &src_prim = resolved->first.GetPrim();
        const auto &src_name = resolved->second;
        if (!src_prim) {
            return std::nullopt;
        }
        if (src_prim.GetPath() == mat_path) {
            return UsdShaderConnection{
                .node = "__material__",
                .output = src_name.GetString()};
        }
        const std::string path_str = src_prim.GetPath().GetString();
        if (visited_paths.insert(path_str).second) {
            worklist.push_back(src_prim);
        }
        return UsdShaderConnection{
            .node = path_str,
            .output = src_name.GetString()};
    };

    // Capture Material interface inputs.
    for (const auto &in : mat.GetInputs()) {
        UsdShaderInput uin;
        pxr::UsdShadeConnectableAPI src;
        pxr::TfToken src_name;
        pxr::UsdShadeAttributeType src_type{};
        if (in.GetConnectedSource(&src, &src_name, &src_type)) {
            uin.connection = enqueue_source(src, src_name, src_type, &uin.value);
        } else {
            pxr::VtValue val;
            if (sample.attribute(in.GetAttr(), &val) && !val.IsEmpty()) {
                uin.value = vt_to_usd_shader_value(val, in.GetAttr(), sample, stage_dir);
            }
        }
        net.material_inputs.insert_or_assign(in.GetBaseName().GetString(),
                                             std::move(uin));
    }

    if (net.surface_output) {
        compose_mtlx_inputs(mat, sample, stage_dir, net, enqueue_source);
    }

    // Match authored mesh primvars to the material interface.
    if (mesh_prim != nullptr) {
        read_mesh_overrides(sample, *mesh_prim, stage_dir, net, override_sig, profile,
            [&](const std::string &base, UsdShaderInput ov) {
                net.material_inputs.insert_or_assign(base, std::move(ov));
            });
    }

    if (surf_out && surf_out.HasConnectedSource()) {
        pxr::UsdShadeConnectableAPI src;
        pxr::TfToken src_name;
        pxr::UsdShadeAttributeType src_type{};
        if (surf_out.GetConnectedSource(&src, &src_name, &src_type)) {
            net.surface_output = enqueue_source(src, src_name, src_type);
        }
    }
    if (vol_out && vol_out.HasConnectedSource()) {
        pxr::UsdShadeConnectableAPI src;
        pxr::TfToken src_name;
        pxr::UsdShadeAttributeType src_type{};
        if (vol_out.GetConnectedSource(&src, &src_name, &src_type)) {
            net.volume_output = enqueue_source(src, src_name, src_type);
        }
    }
    if (disp_out && disp_out.HasConnectedSource()) {
        pxr::UsdShadeConnectableAPI src;
        pxr::TfToken src_name;
        pxr::UsdShadeAttributeType src_type{};
        if (disp_out.GetConnectedSource(&src, &src_name, &src_type)) {
            net.displacement_output = enqueue_source(src, src_name, src_type);
        }
    }

    for (std::size_t idx = 0u; idx < worklist.size(); ++idx) {
        const pxr::UsdPrim &sprim = worklist[idx];
        pxr::UsdShadeShader shader(sprim);
        if (!shader) {
            continue;
        }
        pxr::TfToken shader_id_tok;
        const bool has_id = shader.GetShaderId(&shader_id_tok);
        pxr::SdfAssetPath mdl_asset;
        const bool has_mdl = shader.GetSourceAsset(&mdl_asset, kMdl);
        if (!has_id && !has_mdl) {
            continue;
        }
        std::string sid;
        MdlWrapperParsed mdl_parsed;
        if (has_mdl) {
            sid = inspect_mdl_shader(shader, &mdl_parsed);
        }
        if (sid.empty() && has_id) {
            sid = shader_id_tok.GetString();
        }
        if (sid.empty()) {
            continue;
        }
        if (!is_supported_mtlx_or_usd_shader(sid)) {
            unknown_shaders.insert(sid);
        }

        UsdShaderNode &unode =
            net.add_node(sprim.GetPath().GetString(), sid);
        if (has_mdl && !mdl_parsed.inputs.empty()) {
            for (auto &[k, v] : mdl_parsed.inputs) {
                unode.inputs.insert_or_assign(k, std::move(v));
            }
        }
        for (const auto &in : shader.GetInputs()) {
            UsdShaderInput uin;
            pxr::UsdShadeConnectableAPI src;
            pxr::TfToken src_name;
            pxr::UsdShadeAttributeType src_type{};
            if (in.GetConnectedSource(&src, &src_name, &src_type)) {
                uin.connection = enqueue_source(src, src_name, src_type, &uin.value);
            }
            pxr::VtValue val;
            if (!uin.value && sample.attribute(in.GetAttr(), &val) && !val.IsEmpty()) {
                uin.value = vt_to_usd_shader_value(val, in.GetAttr(), sample, stage_dir);
            }
            const std::string in_name = in.GetBaseName().GetString();
            if (has_mdl && unode.inputs.contains(in_name)) {
                // GetInputs also enumerates declarations. A material interface
                // without a value supplies no argument, so use the shader's
                // own input and finally the selected MDL preset. An authored
                // empty asset (@@), zero or false *is* a value.
                if (uin.connection && uin.connection->node == "__material__") {
                    const auto it = net.material_inputs.find(uin.connection->output);
                    if (it != net.material_inputs.end() && !it->second.value && !it->second.connection) {
                        uin.connection.reset();
                    }
                }
                if (!uin.connection && !uin.value && val.IsEmpty()) continue;
            }
            // Attribute metadata belongs to the bound asset. A composed
            // color space takes precedence over a wrapper's texture default.
            // Leave auto/absent alone so the declared role still applies.
            if (sid.starts_with("ND_image_") && in_name == "file") {
                // Match MaterialX file inputs from XML when the node is
                // authored directly in USD. An explicit input takes priority.
                const auto cs = in.GetAttr().GetColorSpace();
                if (!cs.IsEmpty()) {
                    unode.inputs.try_emplace(
                        "colorspace", UsdShaderInput{.value = cs.GetString()});
                }
            }
            if (has_mdl && in.GetTypeName() == pxr::SdfValueTypeNames->Asset) {
                const auto hint = to_lower_ascii(in.GetAttr().GetColorSpace().GetString());
                if (hint == "raw" || hint == "linear" || hint == "srgb") {
                    unode.inputs.insert_or_assign(
                        in_name + "__colorspace", UsdShaderInput{.value = hint, .connection = {}});
                }
            }
            unode.inputs.insert_or_assign(in_name, std::move(uin));
        }
    }

    return net.surface_output.has_value() || net.volume_output.has_value();
}

[[nodiscard]] PtexDisplacementSpec extract_displacement_spec_from_network(
    const UsdShaderNetwork &net,
    const std::filesystem::path &stage_dir) {
    PtexDisplacementSpec spec;
    auto resolve_input = [&](const UsdShaderInput *in) -> const UsdShaderInput * {
        const UsdShaderInput *cur = in;
        int guard = 0;
        while (cur != nullptr && cur->connection &&
               (cur->connection->node.empty() || cur->connection->node == "__material__") &&
               guard++ < 8) {
            const auto it = net.material_inputs.find(cur->connection->output);
            cur = (it != net.material_inputs.end()) ? &it->second : nullptr;
        }
        return cur;
    };
    auto find_in = [&](const UsdShaderNode &n, std::initializer_list<std::string_view> names)
        -> const UsdShaderInput * {
        for (const auto nm : names) {
            if (const auto it = n.inputs.find(nm); it != n.inputs.end()) {
                return &it->second;
            }
        }
        return nullptr;
    };
    auto read_float = [&](const UsdShaderInput *in) -> std::optional<float> {
        const auto *r = resolve_input(in);
        if (r == nullptr || !r->value) return std::nullopt;
        if (const auto *f = std::get_if<float>(&*r->value)) return *f;
        if (const auto *d = std::get_if<double>(&*r->value)) return static_cast<float>(*d);
        if (const auto *i = std::get_if<std::int64_t>(&*r->value)) return static_cast<float>(*i);
        return std::nullopt;
    };
    auto read_int = [&](const UsdShaderInput *in) -> std::optional<int> {
        const auto *r = resolve_input(in);
        if (r == nullptr || !r->value) return std::nullopt;
        if (const auto *i = std::get_if<std::int64_t>(&*r->value)) return static_cast<int>(*i);
        if (const auto *f = std::get_if<float>(&*r->value)) return static_cast<int>(*f);
        return std::nullopt;
    };
    auto read_path = [&](const UsdShaderInput *in) -> std::filesystem::path {
        const auto *r = resolve_input(in);
        if (r == nullptr || !r->value) return {};
        std::string raw;
        if (const auto *a = std::get_if<UsdShaderAsset>(&*r->value)) raw = a->path;
        else if (const auto *s = std::get_if<std::string>(&*r->value)) raw = *s;
        if (raw.empty()) return {};
        std::filesystem::path p{raw};
        if (p.is_relative() && !stage_dir.empty()) p = stage_dir / p;
        p = p.lexically_normal();
        return is_apple_double(p) ? std::filesystem::path{} : p;
    };

    auto collect_disp_terms = [&](auto &self, const UsdShaderConnection &conn, int depth) -> void {
        if (depth > 8 || conn.node.empty() || conn.node == "__material__") return;
        const auto *node = net.find_node(conn.node);
        if (node == nullptr) return;
        if (node->shader_id == "PxrPtexture" || node->shader_id == "HwPtexTexture_1") {
            const auto p = read_path(find_in(*node, {"filename", "file"}));
            if (!p.empty()) {
                spec.multiply_terms.push_back(PtexDisplacementTerm{.ptex_path = p});
            }
        } else if (node->shader_id == "PxrBlend") {
            const auto *top_in = resolve_input(find_in(*node, {"topRGB", "top"}));
            const auto *bot_in = resolve_input(find_in(*node, {"bottomRGB", "bottom"}));
            if (top_in != nullptr && top_in->connection) {
                self(self, *top_in->connection, depth + 1);
            }
            if (bot_in != nullptr && bot_in->connection) {
                self(self, *bot_in->connection, depth + 1);
            }
        } else if (node->shader_id == "PxrDispTransform") {
            if (const auto rm = read_int(find_in(*node, {"dispRemapMode"}))) spec.remap_mode = *rm;
            if (const auto dc = read_float(find_in(*node, {"dispCenter", "dispOffset"}))) spec.center = *dc;
            if (const auto dh = read_float(find_in(*node, {"dispHeight"}))) spec.height = *dh;
            if (const auto dd = read_float(find_in(*node, {"dispDepth"}))) spec.depth = *dd;
            const auto *sc_in = resolve_input(find_in(*node, {"dispScalar", "dispVector"}));
            if (sc_in != nullptr && sc_in->connection) {
                self(self, *sc_in->connection, depth + 1);
            }
        }
    };

    if (net.displacement_output) {
        if (const auto *disp_node = net.find_node(net.displacement_output->node);
            disp_node != nullptr && disp_node->shader_id == "PxrDisplace") {
            if (const auto amt = read_float(find_in(*disp_node, {"dispAmount", "dispScale"}))) {
                spec.amount = *amt;
            }
            if (const auto *sc_in = resolve_input(find_in(*disp_node, {"dispScalar"}));
                sc_in != nullptr && sc_in->connection) {
                collect_disp_terms(collect_disp_terms, *sc_in->connection, 0);
            }
        } else {
            collect_disp_terms(collect_disp_terms, *net.displacement_output, 0);
        }
    }

    if (std::abs(spec.amount) <= 1.0e-7f) {
        if (const auto it = net.material_inputs.find("dispScale"); it != net.material_inputs.end()) {
            if (const auto amt = read_float(&it->second)) spec.amount = *amt;
        }
    }
    if (const auto it = net.material_inputs.find("dispOffset"); it != net.material_inputs.end()) {
        if (const auto dc = read_float(&it->second)) spec.center = *dc;
    }
    if (const auto it = net.material_inputs.find("dispRemapMode"); it != net.material_inputs.end()) {
        if (const auto rm = read_int(&it->second)) spec.remap_mode = *rm;
    }
    if (spec.multiply_terms.empty()) {
        if (const auto it = net.material_inputs.find("displacementMap"); it != net.material_inputs.end()) {
            const auto p = read_path(&it->second);
            if (!p.empty()) {
                spec.multiply_terms.push_back(PtexDisplacementTerm{.ptex_path = p});
            }
        }
    }
    spec.enabled = (std::abs(spec.amount) > 1.0e-7f && !spec.multiply_terms.empty());
    return spec;
}

}// namespace
#endif// PSYCLES_HAS_OPENUSD

UsdLoadResult UsdSceneSession::load_usd_file(
    const std::filesystem::path &usd_path,
    const UsdLoadOptions &options) {
    UsdLoadResult out;
#ifndef PSYCLES_HAS_OPENUSD
    (void)usd_path;
    (void)options;
    out.diagnostics.push_back(
        "OpenUSD (pxr) support was not enabled at build time; cannot load '" +
        usd_path.string() + "'");
    return out;
#else
    if (options.time_code && !std::isfinite(*options.time_code)) {
        out.diagnostics.push_back("Non-finite USD frame");
        return out;
    }
    const UsdSample sample{options.time_code};
    const auto t_start = std::chrono::steady_clock::now();
    UsdLoadProfile profile{t_start};

    if (options.debug_material_color.has_value() != !options.debug_material_match.empty()) {
        out.diagnostics.push_back(
            "Debug material override requires both a color and a prim or material path substring");
        return out;
    }
    if (is_apple_double(usd_path)) {
        out.diagnostics.push_back(
            "Refusing AppleDouble metadata file '" + usd_path.string() + "'");
        return out;
    }
    if (!std::filesystem::exists(usd_path)) {
        out.diagnostics.push_back(
            "USD file does not exist: '" + usd_path.string() + "'");
        return out;
    }

    const pxr::UsdStage::InitialLoadSet load_set =
        options.load_payloads ? pxr::UsdStage::LoadAll
                              : pxr::UsdStage::LoadNone;
    const auto stage = pxr::UsdStage::Open(usd_path.string(), load_set);
    profile.finish("stage_open");
    if (!stage) {
        out.diagnostics.push_back(
            "OpenUSD failed to open stage '" + usd_path.string() + "'");
        return out;
    }

    _timing = UsdStageTiming{
        .has_time_range = stage->HasAuthoredTimeCodeRange(),
        .start_time_code = stage->GetStartTimeCode(),
        .end_time_code = stage->GetEndTimeCode(),
        .time_codes_per_second = stage->GetTimeCodesPerSecond(),
        .frames_per_second = stage->GetFramesPerSecond()};
    out.timing = _timing;

    const RenderPurposes purposes{stage};
    bool stage_enable_dof = true;
    {
        pxr::UsdPrim settings_prim;
        if (const auto rs = pxr::UsdRenderSettings::GetStageRenderSettings(stage)) {
            settings_prim = rs.GetPrim();
        } else {
            settings_prim = stage->GetPrimAtPath(pxr::SdfPath("/Render/rendersettings"));
        }
        if (settings_prim) {
            if (const auto dof_attr = settings_prim.GetAttribute(pxr::TfToken("karma:global:enable_dof"));
                dof_attr && dof_attr.HasValue()) {
                bool val = true;
                if (sample.attribute(dof_attr, &val)) {
                    stage_enable_dof = val;
                }
            }
        }
    }
    const bool effective_enable_dof = options.explicit_depth_of_field
        ? options.enable_depth_of_field
        : (options.enable_depth_of_field && stage_enable_dof);
    const std::filesystem::path stage_dir = usd_path.parent_path();

    _database = contract::SceneDatabase{};
    _retained_openusd.reset();
    _timing = {};
    _material_ids.clear();
    _image_ids.clear();
    _geometry_ids.clear();
    _instance_ids.clear();
    _light_ids.clear();
    _camera_ids.clear();
    _next_id = 1u;

    _space = {};
    _space.up_axis =
        (pxr::UsdGeomGetStageUpAxis(stage) == pxr::UsdGeomTokens->z)
            ? UsdUpAxis::z
            : UsdUpAxis::y;
    const double mpu = pxr::UsdGeomGetStageMetersPerUnit(stage);
    _space.meters_per_unit =
        (mpu > 0.0) ? static_cast<float>(mpu) : 1.0f;
    out.space = _space;

    contract::SceneDelta delta;
    delta.base_revision = _database.snapshot().revision;
    StaticMeshInterner static_meshes;

    const auto filter_tokens = split_filter_tokens(options.element_filter);
    auto root_prim = stage->GetDefaultPrim();
    if (!root_prim) {
        for (const auto &child : stage->GetPseudoRoot().GetChildren()) {
            root_prim = child;
            break;
        }
    }
    const std::string root_path_str =
        root_prim ? root_prim.GetPath().GetString() : std::string{};
    const auto no_shadow_tokens = split_filter_tokens(options.no_shadow_elements);
    const auto caster_tokens = split_filter_tokens(options.caustics_casters);
    const auto receiver_tokens = split_filter_tokens(options.caustics_receivers);
    const auto caustics_light_tokens = split_filter_tokens(options.caustics_lights);
    // Keep absolute paths intact. The existing element filters strip their
    // prefixes, which would conflate unrelated lamps with identical names.
    std::unordered_map<std::string, std::size_t> photon_only_matches;
    for (std::size_t start = 0u; start < options.photon_only_lights.size();) {
        const auto end = options.photon_only_lights.find_first_of(",; \t", start);
        if (start != end) {
            photon_only_matches.emplace(options.photon_only_lights.substr(start, end - start), 0u);
        }
        if (end == std::string::npos) { break; }
        start = end + 1u;
    }
    if (!options.photon_only_lights.empty() && photon_only_matches.empty()) {
        out.diagnostics.emplace_back("Missing photon-only analytic light name or USD path");
        out.ok = false;
        return out;
    }
    const auto disable_light_tokens = split_filter_tokens(options.disable_lights);
    const auto curve_filter_tokens = split_filter_tokens(options.curves_elements);
    const auto pi_filter_tokens = split_filter_tokens(options.instancers_elements);
    auto has_all_token = [](const std::vector<std::string> &toks) {
        for (const auto &t : toks) {
            if (to_lower_ascii(t) == "all") return true;
        }
        return false;
    };
    const bool casters_all = has_all_token(caster_tokens);
    const bool receivers_all = has_all_token(receiver_tokens);
    const bool caustics_lights_all = has_all_token(caustics_light_tokens);
    detail::RayVisibilityResolver ray_visibility;
    detail::LightLinkResolver light_links(stage);
    auto resolve_inst_flags = [&](const pxr::UsdPrim &prim,
                                  std::uint32_t &vis_mask,
                                  bool &is_caster,
                                  bool &is_receiver) {
        vis_mask = ray_visibility.resolve(sample, prim).resolved();
        if (!no_shadow_tokens.empty() &&
            element_tokens_allow_prim(no_shadow_tokens, prim)) {
            vis_mask &= ~contract::visibility_bit(contract::RayVisibility::shadow);
        }
        is_caster = !caster_tokens.empty() &&
                    (casters_all || element_tokens_allow_prim(caster_tokens, prim));
        is_receiver = !receiver_tokens.empty() &&
                      (receivers_all || element_tokens_allow_prim(receiver_tokens, prim));
    };

    struct FrustumCuller {
        bool enabled{false};
        Mat4f world_to_cam{};
        float tan_hx{1.0f};
        float tan_hy{1.0f};
        float sec_x{1.41421356f};
        float sec_y{1.41421356f};

        [[nodiscard]] bool keeps_sphere(Vec3f center_core, float radius_core) const noexcept {
            if (!enabled) {
                return true;
            }
            const Vec3f c = transform_point_mat4(world_to_cam, center_core);
            const float dist2 = c.x * c.x + c.y * c.y + c.z * c.z;
            if (dist2 <= radius_core * radius_core) {
                return true;
            }
            if (c.z >= 0.0f) {
                return false;
            }
            const float neg_z = -c.z;
            return (std::abs(c.x) <= neg_z * tan_hx + radius_core * sec_x) &&
                   (std::abs(c.y) <= neg_z * tan_hy + radius_core * sec_y);
        }
    };
    FrustumCuller pi_culler{};
    struct PiCamView {
        bool valid{false};
        Mat4f world_to_camera{};
        float focal_pixels{0.0f};
        float near_clip{1.0e-3f};
    } pi_cam_view;
    SubdivisionView subdivision_view{};
    AdaptiveSubdivisionStats subdivision_stats{};
    struct SubdivisionPolicy {
        bool adaptive_outside{};
        int minimum_level{};
        std::optional<int> uniform_level;
        bool valid{true};
    };
    struct SharedSurface {
        std::vector<Mat4f> placements;
        SubdivisionPolicy policy;
    };
    std::unordered_map<std::string, SharedSurface> subdivision_instances;
    // An authored uniform iteration count takes precedence over the size
    // heuristic only in auto mode. Never opt a polygonal cage into subdivision.
    const auto authored_uniform_level = [&](const pxr::UsdPrim &p) -> std::optional<int> {
        if (options.subdiv_level >= 0 || options.flat_cage || options.adaptive_subdivision) {
            return std::nullopt;
        }
        static const pxr::TfToken iterations{"arnold:subdiv_iterations"};
        static const pxr::TfToken type{"arnold:subdiv_type"};
        const pxr::UsdGeomPrimvarsAPI api{p};
        const auto attr = [&](const pxr::TfToken &name) {
            const auto pv = api.FindPrimvarWithInheritance(name);
            return pv && pv.GetInterpolation() == pxr::UsdGeomTokens->constant &&
                           !pv.IsIndexed() ? pv.GetAttr() : pxr::UsdAttribute{};
        };
        const auto count = attr(iterations);
        pxr::VtValue value;
        if (!count || !sample.attribute(count, &value)) return std::nullopt;
        int level = -1;
        if (value.IsHolding<unsigned char>()) level = value.UncheckedGet<unsigned char>();
        if (value.IsHolding<int>()) level = value.UncheckedGet<int>();
        if (level < 0 || level > 4) return std::nullopt;
        if (const auto scheme = attr(type)) {
            pxr::TfToken mode;
            if (sample.attribute(scheme, &mode)) {
                if (mode == pxr::UsdGeomTokens->none) return 0;
                if (mode != pxr::TfToken{"catclark"}) return std::nullopt;
            }
        }
        return level;
    };
    // Constant primvars may be set on the mesh or inherited from an asset
    // or instance root. Read each opinion at the chosen USD time.
    const auto subdivision_policy = [&](const pxr::UsdPrim &p) {
        SubdivisionPolicy result{options.adaptive_offscreen};
        result.uniform_level = authored_uniform_level(p);
        const pxr::UsdGeomPrimvarsAPI api{p};
        static const pxr::TfToken outside{"psycles:subdivision:offscreen"};
        static const pxr::TfToken minimum{"psycles:subdivision:minLevel"};
        if (const auto pv = api.FindPrimvarWithInheritance(outside); pv && pv.HasValue()) {
            pxr::TfToken mode;
            result.valid = pv.GetInterpolation() == pxr::UsdGeomTokens->constant &&
                           !pv.IsIndexed() && sample.attribute(pv.GetAttr(), &mode) &&
                           (mode == pxr::TfToken{"adaptive"} || mode == pxr::TfToken{"auto"});
            result.adaptive_outside = mode == pxr::TfToken{"adaptive"};
        }
        if (const auto pv = api.FindPrimvarWithInheritance(minimum); pv && pv.HasValue()) {
            // Limit to the largest power-of-two edge rate representable by
            // Bfr's signed facet and coordinate counts.
            result.valid = result.valid && pv.GetInterpolation() == pxr::UsdGeomTokens->constant &&
                           !pv.IsIndexed() && sample.attribute(pv.GetAttr(), &result.minimum_level) &&
                           result.minimum_level >= 0 && result.minimum_level <= 14;
        }
        return result;
    };
    std::size_t subdivision_protected = 0u, subdivision_rejected = 0u;
    if (options.adaptive_subdivision) {
#ifndef PSYCLES_USD_WITH_OPENSUBDIV
        out.diagnostics.emplace_back("Adaptive tessellation requires OpenSubdiv Bfr support");
        return out;
#endif
        if (!options.film_width || !options.film_height ||
            !(options.subdivision_pixel_error > 0.f && std::isfinite(options.subdivision_pixel_error)) ||
            options.flat_cage) {
            out.diagnostics.emplace_back("Adaptive tessellation requires a full film size, positive "
                                         "pixel error and a smooth surface");
            return out;
        }
    }
    if (options.include_point_instancers && options.use_authored_camera_model &&
        options.pi_cull_frustum_margin_deg >= 0.0f) {
        out.diagnostics.push_back("Skipping rectilinear frustum culling for authored camera models");
    }
    const bool cull_pi = options.include_point_instancers && !options.use_authored_camera_model &&
                         options.pi_cull_frustum_margin_deg >= 0.0f;
    if (cull_pi || options.adaptive_subdivision ||
        (options.include_point_instancers && options.subdiv_level < 0)) {
        pxr::UsdGeomXformCache cam_xf_cache{sample.time()};
        pxr::UsdPrim chosen_cam;
        pxr::UsdPrim first_cam_prim;
        auto cam_range = pxr::UsdPrimRange::Stage(
            stage, pxr::UsdTraverseInstanceProxies());
        for (auto it = cam_range.begin(); it != cam_range.end(); ++it) {
            const pxr::UsdPrim p = *it;
            if (p.IsPseudoRoot()) {
                continue;
            }
            if (!p.IsActive()) {
                it.PruneChildren();
                continue;
            }
            if (p.IsA<pxr::UsdGeomImageable>() && !p.IsA<pxr::UsdGeomCamera>()) {
                const pxr::UsdGeomImageable img(p);
                pxr::TfToken vis_tok;
                if (sample.attribute(img.GetVisibilityAttr(), &vis_tok) &&
                    vis_tok == pxr::UsdGeomTokens->invisible) {
                    it.PruneChildren();
                    continue;
                }
            }
            if (p.IsA<pxr::UsdGeomCamera>()) {
                if (!first_cam_prim) {
                    first_cam_prim = p;
                }
                if (!options.camera_name.empty() &&
                    (p.GetName().GetString() == options.camera_name ||
                     p.GetPath().GetString() == options.camera_name)) {
                    chosen_cam = p;
                    break;
                }
            }
        }
        if (!chosen_cam) {
            chosen_cam = first_cam_prim;
        }
        if (chosen_cam) {
            const pxr::UsdGeomCamera usd_cam(chosen_cam);
            float focal_mm = 35.0f;
            float haperture = 36.0f;
            float vaperture = 20.25f;
            sample.attribute(usd_cam.GetFocalLengthAttr(), &focal_mm);
            sample.attribute(usd_cam.GetHorizontalApertureAttr(), &haperture);
            sample.attribute(usd_cam.GetVerticalApertureAttr(), &vaperture);
            detail::fit_camera_window(haperture, vaperture, options.camera_fit_aspect);
            const Mat4f cam_world = usd_camera_transform_to_core(
                _space,
                mat4d_to_core_mat4f(
                    sample.world(cam_xf_cache, chosen_cam)));
            Mat4f w2c{};
            if (invert_mat4(cam_world, w2c)) {
                constexpr float kPiCull = 3.14159265358979323846f;
                const float margin_rad =
                    options.pi_cull_frustum_margin_deg * (kPiCull / 180.0f);
                const float max_half = 89.0f * (kPiCull / 180.0f);
                const float half_h = std::atan(
                    haperture / std::max(2.0f * focal_mm, 1.0e-5f));
                const float half_v = std::atan(
                    vaperture / std::max(2.0f * focal_mm, 1.0e-5f));
                const float clamped_h = std::clamp(half_h + margin_rad, 1.0e-4f, max_half);
                const float clamped_v = std::clamp(half_v + margin_rad, 1.0e-4f, max_half);
                // Gathering projection information must never enable instance culling.
                pi_culler.enabled = cull_pi;
                pxr::GfVec2f clip{0.01f, 1e6f};
                sample.attribute(usd_cam.GetClippingRangeAttr(), &clip);
                const float near_m = std::max(clip[0] * _space.meters_per_unit, 1.e-5f);
                if (haperture > 0.f && vaperture > 0.f && focal_mm > 0.f) {
                    const float fw = options.film_width > 0u
                        ? static_cast<float>(options.film_width) : 1920.0f;
                    const float fh = options.film_height > 0u
                        ? static_cast<float>(options.film_height) : 1080.0f;
                    pi_cam_view.valid = true;
                    pi_cam_view.world_to_camera = w2c;
                    pi_cam_view.focal_pixels = std::max(
                        fw * focal_mm / haperture,
                        fh * focal_mm / vaperture);
                    pi_cam_view.near_clip = near_m;
                }
                if (options.adaptive_subdivision && haperture > 0.f && vaperture > 0.f &&
                    focal_mm > 0.f) {
                    const float x = haperture / (2.f * focal_mm);
                    const float y = vaperture / (2.f * focal_mm);
                    subdivision_view = {
                        w2c,
                        std::max(static_cast<float>(options.film_width) * focal_mm / haperture,
                                 static_cast<float>(options.film_height) * focal_mm / vaperture),
                        near_m,
                        1.f / std::sqrt(1.f + x*x + y*y)};
                    pxr::TfToken projection = pxr::UsdGeomTokens->perspective;
                    sample.attribute(usd_cam.GetProjectionAttr(), &projection);
                    if (projection == pxr::UsdGeomTokens->perspective && !options.use_authored_camera_model) {
                        // Cover the complete film, two filter pixels beyond each
                        // edge and every aperture origin at every focus distance.
                        contract::CameraDesc lens;
                        lens.projection = contract::CameraProjection::perspective;
                        if (effective_enable_dof) {
                            float stop{}, focus{};
                            sample.attribute(usd_cam.GetFStopAttr(), &stop);
                            sample.attribute(usd_cam.GetFocusDistanceAttr(), &focus);
                            detail::set_camera_focus(lens, _space, focal_mm, stop, focus);
                        }
                        const float falloff = lens.focal_distance > 0.f
                            ? lens.aperture_radius / lens.focal_distance : 0.f;
                        subdivision_view.tan_x = x * (1.f + 4.f / options.film_width) + falloff;
                        subdivision_view.tan_y = y * (1.f + 4.f / options.film_height) + falloff;
                        subdivision_view.lens_radius = lens.aperture_radius;
                    }
                }
                pi_culler.world_to_cam = w2c;
                pi_culler.tan_hx = std::tan(clamped_h);
                pi_culler.tan_hy = std::tan(clamped_v);
                pi_culler.sec_x = std::sqrt(1.0f + pi_culler.tan_hx * pi_culler.tan_hx);
                pi_culler.sec_y = std::sqrt(1.0f + pi_culler.tan_hy * pi_culler.tan_hy);
            }
        }
    }

    if (options.adaptive_subdivision) {
        if (!(subdivision_view.focal_pixels > 0.f)) {
            out.diagnostics.emplace_back("Adaptive tessellation requires a valid camera");
            return out;
        }
        // Native instances share one evaluator result. Evaluate the error at
        // every occurrence, including occurrences outside the camera gate.
        pxr::UsdGeomXformCache transforms{sample.time()};
        for (const auto &p : pxr::UsdPrimRange::Stage(stage, pxr::UsdTraverseInstanceProxies())) {
            if (!p.IsInstanceProxy() || !p.IsA<pxr::UsdGeomMesh>()) { continue; }
            if (const auto proto = p.GetPrimInPrototype()) {
                auto &group = subdivision_instances[proto.GetPath().GetString()];
                group.placements.push_back(
                    usd_transform_to_core(_space, mat4d_to_core_mat4f(sample.world(transforms, p))));
                const auto policy = subdivision_policy(p);
                group.policy.adaptive_outside |= policy.adaptive_outside;
                group.policy.minimum_level = std::max(group.policy.minimum_level, policy.minimum_level);
                group.policy.valid &= policy.valid;
            }
        }
    }

    struct PendingPointInstancer {
        pxr::UsdPrim prim;
        pxr::GfMatrix4d world_gf{1.0};
        std::uint32_t visibility_mask{contract::all_ray_visibility};
        bool is_caustics_caster{false};
        bool is_caustics_receiver{false};
    };
    std::vector<PendingPointInstancer> pending_instancers;
    std::unordered_map<std::string, std::vector<contract::GeometryId>> curve_proto_cache;
    std::map<std::string, std::vector<contract::GeometryId>> reconcile_curve_chunks;
    auto build_curve_chunks = [&](const pxr::UsdGeomCurves &curves,
                                  pxr::VtArray<int> vcounts,
                                  const std::string &geom_name,
                                  const std::string &reg_key_prefix,
                                  contract::MaterialId mat_id,
                                  bool is_ri_surface,
                                  std::vector<contract::GeometryId> &out_gids) -> bool {
        const auto curve_timer = profile.measure(profile.curve);
        pxr::VtArray<pxr::GfVec3f> points;
        sample.attribute(curves.GetPointsAttr(), &points);
        const auto layout = read_curve_layout(sample, curves, vcounts, points.size());
        const auto reject = [&](const std::string &why) {
            out.stats.unsupported_curves += std::max<std::uint64_t>(vcounts.size(), 1u);
            out.diagnostics.emplace_back(geom_name + " " + why);
            return false;
        };
        if (!layout) { return reject("invalid or unsupported curve basis, wrap or topology"); }
        const auto c_basis = layout->basis;
        auto widths = read_curve_widths(sample, curves);
        auto uv_sources = read_curve_uvs(sample, curves.GetPrim(), vcounts, points.size(),
                                         layout->varying, options.curve_uv_pair, out.diagnostics);
        CurveNormals normals;
        bool varying_normals{};
        if (!read_curve_normals(sample, curves, vcounts, points.size(), layout->varying,
                                normals, varying_normals, out.diagnostics)) {
            return reject("invalid or unsupported curve normals");
        }
        if (!prepare_curve_controls(curves, sample, vcounts, points, widths, *layout,
                                    &uv_sources, &normals)) {
            if (!widths.supported(vcounts.size(), points.size(), layout->varying)) {
                return reject("invalid or unsupported curve widths (" +
                              widths.interpolation.GetString() +
                              ", count=" + std::to_string(widths.values.size()) + ")");
            }
            return reject("unsupported NURBS (requires complete cubic polynomial knot spans)");
        }
        const bool varying_widths = widths.interpolation == pxr::UsdGeomTokens->varying &&
                                    !widths.values.empty();
        const std::size_t min_pts = layout->minimum_points();
        constexpr std::size_t kMaxCurvesPerChunk = 1'000'000u;
        std::size_t varying_cursor = 0u;
        const std::size_t total_c = vcounts.size();
        std::size_t pt_cursor = 0u;
        std::optional<bool> explicit_roundcurve;
        {
            const pxr::UsdGeomPrimvarsAPI pv_api{curves.GetPrim()};
            auto check_round_attr = [&](const pxr::UsdAttribute &attr) -> std::optional<bool> {
                if (!attr || !attr.HasValue()) { return std::nullopt; }
                int iv = 0;
                if (sample.attribute(attr, &iv)) { return iv != 0; }
                bool bv = false;
                if (sample.attribute(attr, &bv)) { return bv; }
                return std::nullopt;
            };
            if (const auto pv = pv_api.FindPrimvarWithInheritance(pxr::TfToken("ri:dice:roundcurve"))) {
                explicit_roundcurve = check_round_attr(pv.GetAttr());
            }
            if (!explicit_roundcurve) {
                explicit_roundcurve = check_round_attr(
                    curves.GetPrim().GetAttribute(pxr::TfToken("ri:dice:roundcurve")));
            }
        }
        const bool ri_ribbon_fallback =
            normals.empty() && contract::curve_uses_four_controls(c_basis) &&
            (explicit_roundcurve.has_value() ? !*explicit_roundcurve : is_ri_surface);
        for (std::size_t c_start = 0u, chunk_idx = 0u; c_start < total_c;
             c_start += kMaxCurvesPerChunk, ++chunk_idx) {
            const std::size_t c_end =
                std::min(total_c, c_start + kMaxCurvesPerChunk);
            contract::CurveGeometryDesc geom;
            geom.name = (total_c > kMaxCurvesPerChunk)
                            ? (geom_name + "#chunk" + std::to_string(chunk_idx))
                            : geom_name;
            geom.shape = ri_ribbon_fallback
                             ? contract::CurveShape::ribbon
                             : basis_curves::shape(c_basis, !normals.empty());
            geom.ray_facing_normals = ri_ribbon_fallback;
            geom.linear_radii = varying_widths && c_basis != contract::CurveBasis::linear;
            geom.linear_normals = varying_normals && c_basis != contract::CurveBasis::linear;
            geom.basis = c_basis;
            geom.subdivisions = 2u;
            geom.material_slots.push_back(mat_id);
            for (const auto name : {"st", "uv", "UVMap"}) {
                if (std::any_of(uv_sources.begin(), uv_sources.end(),
                                [&](const auto &src) { return src.name == name; })) {
                    geom.default_uv_layer = name;
                    break;
                }
            }
            for (std::size_t ci = c_start; ci < c_end; ++ci) {
                const std::size_t cnt =
                    static_cast<std::size_t>(std::max(0, vcounts[ci]));
                if (pt_cursor + cnt > points.size()) {
                    pt_cursor = points.size();
                    break;
                }
                if (cnt >= min_pts) {
                    if (layout->key_count(cnt) >
                        std::numeric_limits<std::uint32_t>::max() - geom.keys.size()) {
                        return reject("curve chunk exceeds uint32 key indexing");
                    }
                    geom.curve_first_key.push_back(
                        static_cast<std::uint32_t>(geom.keys.size()));
                    geom.curve_material_slots.push_back(0u);
                    for (const auto &src : uv_sources) {
                        src.append(geom, *layout, ci, pt_cursor, varying_cursor, cnt);
                    }
                    layout->visit_keys(cnt, [&](std::size_t k, std::size_t knot) {
                        const auto point = pt_cursor + k;
                        const auto varying = varying_cursor + knot;
                        const auto &pt = points.cdata()[point];
                        const float rad = widths.radius(ci, varying_widths ? varying : point);
                        geom.keys.push_back({pt[0], pt[1], pt[2], rad});
                        if (!normals.empty()) {
                            const auto &n = normals.cdata()[varying_normals ? varying : point];
                            geom.orientation_normals.push_back({n[0], n[1], n[2]});
                        }
                    });
                    if (!layout->finish_strand(geom)) {
                        return reject("non-finite pinned curve endpoint");
                    }
                }
                pt_cursor += cnt;
                varying_cursor += layout->varying_count(cnt);
            }
            if (!geom.curve_first_key.empty()) {
                const std::uint64_t emitted_in_chunk = geom.curve_first_key.size();
                const contract::GeometryId gid{_next_id++};
                delta.emplace<contract::UpsertCurveGeometry>(gid, std::move(geom));
                if (!reg_key_prefix.empty()) {
                    _geometry_ids.try_emplace(
                        reg_key_prefix + "#c" + std::to_string(chunk_idx), gid);
                }
                out_gids.push_back(gid);
                ++out.stats.emitted_geometries;
                ++out.stats.emitted_curve_geometries;
                out.stats.emitted_curves += emitted_in_chunk;
            }
        }
        return !out_gids.empty();
    };
    std::unordered_set<std::string> dumped_material_keys;
    auto format_socket_value = [](const SocketValue &sv) -> std::string {
        std::ostringstream oss;
        std::visit(
            [&](const auto &v) {
                using T = std::decay_t<decltype(v)>;
                if constexpr (std::is_same_v<T, bool>) {
                    oss << (v ? "true" : "false");
                } else if constexpr (std::is_same_v<T, Vec2f>) {
                    oss << "(" << v.x << "," << v.y << ")";
                } else if constexpr (std::is_same_v<T, Vec3f>) {
                    oss << "(" << v.x << "," << v.y << "," << v.z << ")";
                } else if constexpr (std::is_same_v<T, Vec4f>) {
                    oss << "(" << v.x << "," << v.y << "," << v.z << "," << v.w << ")";
                } else if constexpr (std::is_same_v<T, Mat4f>) {
                    oss << "<mat4>";
                } else {
                    oss << v;
                }
            },
            sv.value);
        return oss.str();
    };

    const DirectMaterialBuilder dmb;
    const UsdMaterialFrontend usd_mat_fe;
    auto is_material_partition_eligible = [](const contract::MaterialDesc &mat) noexcept {
        if (mat.shader.root(contract::ShaderDomain::volume).has_value()) {
            return false;
        }
        auto constant_socket = [&](const contract::ShaderNode &node, std::string_view name,
                                   float fallback) noexcept -> std::optional<float> {
            const auto it = node.inputs.find(name);
            if (it == node.inputs.end()) {
                return fallback;
            }
            const contract::InputBinding *binding = &it->second;
            if (binding->source) {
                // The USD frontend lowers authored scalar material interface inputs
                // to constant_float.Value nodes, including fully opaque opacity.
                const auto &src = *binding->source;
                const auto *source = mat.shader.find(src.node);
                if (!source || source->type != compiler::node_type::constant_float ||
                    src.socket != "Value") {
                    return std::nullopt;
                }
                const auto value = source->inputs.find("Value");
                if (value == source->inputs.end()) {
                    return 0.0f;
                }
                binding = &value->second;
                if (binding->source) {
                    return std::nullopt;
                }
                fallback = 0.0f;
            }
            if (!binding->value) {
                return fallback;
            }
            if (const auto *f = std::get_if<float>(&binding->value->value); f && std::isfinite(*f)) {
                return *f;
            }
            return std::nullopt;
        };
        for (const auto &node : mat.shader.nodes()) {
            if (node.type == compiler::node_type::emission ||
                node.type == compiler::node_type::transparent_bsdf ||
                node.type == compiler::node_type::translucent_bsdf ||
                node.type == compiler::node_type::refraction_bsdf ||
                node.type == compiler::node_type::glass_bsdf ||
                node.type == compiler::node_type::subsurface_scattering ||
                node.type == compiler::node_type::holdout ||
                node.type == compiler::node_type::ray_portal_bsdf ||
                node.type == "psycles.ambient_occlusion" ||
                node.type.starts_with("psycles.volume.")) {
                return false;
            }
            if (node.type == compiler::node_type::principled_bsdf) {
                for (const char *name : {"EmissionStrength", "Emission Strength",
                                         "TransmissionWeight", "Transmission Weight",
                                         "SubsurfaceWeight", "Subsurface Weight"}) {
                    const auto weight = constant_socket(node, name, 0.0f);
                    if (!weight || *weight > 0.0f) {
                        return false;
                    }
                }
                const auto alpha = constant_socket(node, "Alpha", 1.0f);
                if (!alpha || *alpha < 1.0f) {
                    return false;
                }
            }
        }
        return true;
    };
    std::unordered_map<std::uint64_t, bool> material_partition_eligible;
    std::unordered_set<std::uint64_t> volume_materials;

    const contract::MaterialId default_mat_id{_next_id++};
    {
        PbrMaterialParams default_pbr;
        default_pbr.name = "UsdDefault";
        default_pbr.base_color = {0.5f, 0.5f, 0.5f};
        default_pbr.roughness = 0.5f;
        auto default_mat = dmb.build_pbr(default_pbr);
        material_partition_eligible[default_mat_id.value] =
            is_material_partition_eligible(default_mat);
        delta.emplace<contract::UpsertMaterial>(
            default_mat_id, std::move(default_mat));
    }
    const auto debug_material_match = to_lower_ascii(options.debug_material_match);
    std::optional<contract::MaterialId> debug_mat_id;
    if (options.debug_material_color) {
        const contract::MaterialId dmid{_next_id++};
        PbrMaterialParams dbg_pbr;
        dbg_pbr.name = "UsdDebugMaterial";
        dbg_pbr.base_color = *options.debug_material_color;
        dbg_pbr.roughness = 0.8f;
        auto dbg_mat = dmb.build_pbr(dbg_pbr);
        material_partition_eligible[dmid.value] =
            is_material_partition_eligible(dbg_mat);
        delta.emplace<contract::UpsertMaterial>(dmid, std::move(dbg_mat));
        debug_mat_id = dmid;
    }

    UdimFiles udim_files;
    bool strict_material_failed = false;
    auto record_strict_failure = [&](std::string msg) {
        if (options.strict) {
            strict_material_failed = true;
        }
        if (out.diagnostics.size() < 128u || options.strict) {
            out.diagnostics.push_back(std::move(msg));
        }
    };
    std::unordered_map<std::string, contract::ImageId> resolved_images;
    std::unordered_map<std::uint64_t, std::filesystem::path> ptex_image_paths;
    std::unordered_map<std::uint64_t, LoadedEnvPreview> env_previews;
    auto resolve_image_asset_impl =
        [&](std::string_view asset_path,
            contract::ImageColorSpace cs,
            bool capture_env_preview,
            std::optional<Vec4f> missing = std::nullopt) -> std::optional<contract::ImageId> {
        if (asset_path.empty()) {
            return std::nullopt;
        }
        auto p = io::image_path_from_utf8(asset_path);
        if (p.is_relative()) {
            p = stage_dir / p;
        }
        p = p.lexically_normal();
        if (is_apple_double(p)) {
            return std::nullopt;
        }
        const auto path_utf8 = io::image_path_utf8(p);
        const bool tiled = path_utf8.find("<UDIM>") != std::string::npos;
        std::string key = path_utf8 + "#" + std::to_string(static_cast<int>(cs));
        if (tiled && missing) {
            for (float c : {missing->x, missing->y, missing->z, missing->w}) {
                key += ":" + std::to_string(std::bit_cast<std::uint32_t>(c));
            }
        }
        if (const auto it = resolved_images.find(key);
            it != resolved_images.end()) {
            return it->second;
        }
        LoadedEnvPreview preview;
        auto img = [&] {
            const auto image_timer = profile.measure(profile.image);
            if (tiled) {
                return udim_files.load(p, cs, options.texture_limit, out.diagnostics);
            }
            return load_image_for_stage(
                p, cs, options.texture_limit, out.diagnostics,
                capture_env_preview ? &preview : nullptr);
        }();
        const bool udim_all_failed = img && img->udim &&
            std::none_of(img->udim->tiles.begin(), img->udim->tiles.end(),
                         [](const auto &tile) { return !tile.load_failed; });
        const bool any_udim_tile_failed = img && img->udim &&
            std::any_of(img->udim->tiles.begin(), img->udim->tiles.end(),
                        [](const auto &tile) { return tile.load_failed; });
        if (!img || img->load_failed || udim_all_failed || any_udim_tile_failed) {
            if (options.strict && (!img || img->load_failed || udim_all_failed || any_udim_tile_failed)) {
                record_strict_failure("Strict mode rejected missing or unreadable texture '" + path_utf8 + "'");
            }
            if (!img || (missing && (img->load_failed || udim_all_failed))) {
                return std::nullopt;
            }
        }
        if (img->udim) img->udim->missing_value = missing;
        const contract::ImageId iid{_next_id++};
        if (img->source_format == "ptex") {
            ptex_image_paths.emplace(iid.value, p);
        }
        if (capture_env_preview && !preview.pixels.empty()) {
            env_previews.emplace(iid.value, std::move(preview));
        }
        delta.emplace<contract::UpsertImage>(iid, std::move(*img));
        _image_ids.emplace(path_utf8, iid);
        resolved_images.emplace(key, iid);
        ++out.stats.emitted_images;
        return iid;
    };
    auto resolve_image_asset =
        [&](std::string_view asset_path,
            contract::ImageColorSpace cs) -> std::optional<contract::ImageId> {
        return resolve_image_asset_impl(asset_path, cs, false);
    };

    std::unordered_map<std::string, contract::MaterialId> material_cache;
    // One immutable graph per full material path within this composed stage.
    // Mesh inputs, bindings and the lowered material remain per occurrence.
    std::unordered_map<std::string, UsdShaderNetwork> base_networks;
    std::unordered_map<std::string, bool> base_network_is_ri;
    std::unordered_map<std::string, PtexDisplacementSpec> material_disp_cache;
    std::unordered_map<std::string, bool> material_is_ri_cache;
    std::unordered_map<std::string, contract::MaterialId> lowered_material_cache;
    std::unordered_map<std::uint64_t, std::vector<std::filesystem::path>> material_ptex_paths;
    std::unordered_map<std::uint64_t, std::set<std::string>> material_uv_names;
    std::set<std::string> unknown_shaders;

    pxr::UsdShadeMaterialBindingAPI::BindingsCache mat_bindings_cache;
    pxr::UsdShadeMaterialBindingAPI::CollectionQueryCache mat_col_cache;

    struct ResolvedBoundMaterial {
        contract::MaterialId id{};
        PtexDisplacementSpec disp{};
        bool is_ri_surface{false};
    };
    const auto bind_material = [&](const pxr::UsdPrim &prim) {
        const auto binding_timer = profile.measure(profile.binding);
        return pxr::UsdShadeMaterialBindingAPI(prim).ComputeBoundMaterial(
            &mat_bindings_cache, &mat_col_cache, material_binding_purpose(options.material_purpose));
    };

    // A descendant can override a restriction on its instance root in
    // either direction. Compare composed proxies, since an explicit enable
    // can look like the default on the prototype. Keep the split consistent
    // across all occurrences, even when only one has a restricted ancestor.
    std::set<pxr::SdfPath> split_proxy_meshes;
    if (options.merge_static_meshes) {
        struct ProxyBindings {
            bool multi_uv{};
            std::vector<pxr::SdfPath> materials;
        };
        std::map<pxr::SdfPath, ProxyBindings> proxies;
        for (const auto &p : pxr::UsdPrimRange::Stage(stage, pxr::UsdTraverseInstanceProxies())) {
            if (!p.IsInstanceProxy() || !p.IsA<pxr::UsdGeomMesh>()) { continue; }
            // A material outside the instance can request a different set
            // on a later copy. Detect this before merging sibling meshes.
            const auto path = p.GetPrimInPrototype().GetPath();
            auto [entry, first] = proxies.try_emplace(path);
            auto &state = entry->second;
            if (first) {
                for (const auto &pv : pxr::UsdGeomPrimvarsAPI(p).GetPrimvars()) {
                    if ((pv.GetTypeName() == pxr::SdfValueTypeNames->TexCoord2fArray ||
                         pv.GetTypeName() == pxr::SdfValueTypeNames->Float2Array) &&
                        pv.GetPrimvarName() != pxr::TfToken("st") && pv.HasAuthoredValue()) {
                        state.multi_uv = true;
                        break;
                    }
                }
            }
            if (state.multi_uv && !split_proxy_meshes.contains(path)) {
                std::vector<pxr::SdfPath> materials;
                const auto add_binding = [&](const pxr::UsdPrim &prim) {
                    const auto material = bind_material(prim).GetPrim();
                    materials.push_back(material && material.IsInstanceProxy()
                        ? material.GetPrimInPrototype().GetPath()
                        : material ? material.GetPath() : pxr::SdfPath{});
                };
                add_binding(p);
                for (const auto &subset : pxr::UsdShadeMaterialBindingAPI(p).GetMaterialBindSubsets()) {
                    add_binding(subset.GetPrim());
                }
                if (first) state.materials = std::move(materials);
                else if (state.materials != materials) split_proxy_meshes.emplace(path);
            }
            auto root = p.GetParent();
            while (root && !root.IsInstance()) { root = root.GetParent(); }
            if (root && (light_links.group(p.GetPath()) != light_links.group(root.GetPath()) ||
                         ray_visibility.resolve(sample, p).resolved() !=
                             ray_visibility.resolve(sample, root).resolved())) {
                split_proxy_meshes.emplace(path);
            }
        }
    }

    // Read the composed stage in bounded batches. Only USD queries run on
    // workers. Binding caches, network publication, lowering, asset loading
    // and every ID assignment stay on the original traversal thread.
    using MeshInputs = std::vector<std::pair<std::string, UsdShaderInput>>;
    struct MaterialRead {
        pxr::UsdPrim prim;
        pxr::UsdShadeMaterial bound;
        UsdShaderNetwork *graph{};
        bool is_ri_surface{false};
        MeshInputs inputs;
        std::string signature;
    };
    std::vector<MaterialRead> reads;
    std::size_t read_index{};
    const auto prepare_material_reads = [&] {
        using Clock = UsdLoadProfile::Clock;
        const auto begin = Clock::now();
        const auto context = pxr::ArGetResolver().GetCurrentContext();
        // Rehashing an unordered_map preserves references to its elements.
        // Finish all insertions before one worker fills each new graph.
        std::vector<std::size_t> fresh;
        for (std::size_t i = 0; i < reads.size(); ++i) {
            auto &row = reads[i];
            row.bound = bind_material(row.prim);
            if (!row.bound) { continue; }
            const auto [it, inserted] = base_networks.try_emplace(row.bound.GetPrim().GetPath().GetString());
            row.graph = &it->second;
            if (inserted) { fresh.push_back(i); }
            else { ++profile.network_hits; }
        }
        const auto graph_begin = Clock::now();
        std::vector<std::set<std::string>> unknown(fresh.size());
        std::vector<std::thread::id> workers(profile.active ? fresh.size() : 0u);
        // Preserve the caller's thread-local resolver context. Worker-local
        // timers never write the outer profile; report wall time per phase.
        psycles::parallel_for(fresh.size(), [&](std::size_t j) {
            if (profile.active) workers[j] = std::this_thread::get_id();
            const pxr::ArResolverContextBinder binder(context);
            auto &row = reads[fresh[j]];
            UsdLoadProfile local{graph_begin};
            std::string unused;
            if (!extract_usd_shader_network(sample, row.bound, nullptr, stage_dir, *row.graph,
                                            unused, unknown[j], local, &row.is_ri_surface,
                                            options.material_purpose)) {
                row.graph->surface_output.reset();
                row.graph->volume_output.reset();
                row.is_ri_surface = false;
            }
        });
        for (const auto i : fresh) {
            base_network_is_ri[reads[i].bound.GetPrim().GetPath().GetString()] = reads[i].is_ri_surface;
        }
        for (const auto &ids : unknown) { unknown_shaders.insert(ids.begin(), ids.end()); }
        profile.extraction.calls += fresh.size();
        profile.extraction.elapsed += Clock::now() - graph_begin;

        const auto input_begin = Clock::now();
        constexpr std::size_t grain = 16u;
        if (profile.active) {
            profile.material_workers.insert(workers.begin(), workers.end());
            workers.resize((reads.size() + grain - 1u) / grain);
        }
        psycles::parallel_for((reads.size() + grain - 1u) / grain, [&](std::size_t block) {
            if (profile.active) workers[block] = std::this_thread::get_id();
            const pxr::ArResolverContextBinder binder(context);
            UsdLoadProfile local{input_begin};
            const auto end = std::min(reads.size(), (block + 1u) * grain);
            for (auto i = block * grain; i < end; ++i) {
                auto &row = reads[i];
                if (!row.graph || (!row.graph->surface_output && !row.graph->volume_output)) {
                    row.graph = nullptr;
                    continue;
                }
                // Never key these reads on a prototype or shader ID. The same
                // network can have different values on each composed proxy.
                read_mesh_overrides(sample, row.prim, stage_dir, *row.graph, row.signature, local,
                    [&](const std::string &base, UsdShaderInput ov) {
                        row.inputs.emplace_back(base, std::move(ov));
                    });
            }
        });
        profile.material_workers.insert(workers.begin(), workers.end());
        for (const auto &row : reads) {
            if (!row.graph) { continue; }
            ++profile.overrides.calls;
            profile.overridden_inputs += row.inputs.size();
        }
        profile.overrides.elapsed += Clock::now() - input_begin;
        for (const auto i : fresh) {
            // Unsupported graphs follow the original default-material path.
            if (!reads[i].graph) { base_networks.erase(reads[i].bound.GetPrim().GetPath().GetString()); }
        }
        ++profile.material_batches;
        profile.prepared_meshes += reads.size();
        profile.prepared_networks += fresh.size();
        const auto elapsed = Clock::now() - begin;
        profile.material_batch_time += elapsed;
        profile.material.elapsed += elapsed;
    };

    // Keep displayColor and displayOpacity separate until a corner is
    // requested. They can have different indices or interpolation modes.
    enum class DisplayDomain { constant, face, point, corner };
    struct DisplayData {
        pxr::VtArray<pxr::GfVec3f> color;
        pxr::VtArray<float> opacity;
        DisplayDomain rgb_domain{}, alpha_domain{};
        bool operator==(const DisplayData &) const = default;

        static std::size_t index(DisplayDomain d, std::size_t face, std::size_t point,
                                 std::size_t corner) noexcept {
            switch (d) {
                case DisplayDomain::face: return face;
                case DisplayDomain::point: return point;
                case DisplayDomain::corner: return corner;
                default: return 0u;
            }
        }
        Vec4f get(std::size_t face, std::size_t point, std::size_t corner) const {
            const auto c = index(rgb_domain, face, point, corner);
            const auto a = index(alpha_domain, face, point, corner);
            auto v = default_display;
            if (c < color.size()) {
                v.x = color[c][0]; v.y = color[c][1]; v.z = color[c][2];
            }
            if (a < opacity.size()) v.w = opacity[a];
            return v;
        }
    };
    std::map<pxr::SdfPath, DisplayData> display_data;
    const auto find_display = [&](const pxr::UsdPrim &prim) -> const DisplayData * {
        if (display_data.empty()) return nullptr;
        const auto it = display_data.find(prim.GetPath());
        return it == display_data.end() ? nullptr : &it->second;
    };
    // A composed material always wins. Only fold a primvar when every
    // addressed element is the same, including for indexed swatches.
    auto unbound_display_material = [&](const pxr::UsdPrim &prim) -> contract::MaterialId {
        const bool mesh = prim.IsA<pxr::UsdGeomMesh>();
        if (!mesh && !prim.IsA<pxr::UsdGeomCurves>()) return default_mat_id;
        const pxr::UsdGeomPrimvarsAPI api{prim};
        DisplayData data;
        auto read = [&](const char *name, auto &values, DisplayDomain &domain) {
            const auto attr = api.FindPrimvarWithInheritance(pxr::TfToken{name});
            if (!attr || !attr.HasValue()) return;
            if (attr.GetElementSize() == 1 && sample.flattened(attr, &values) && !values.empty()) {
                const auto finite = [](const auto &v) {
                    if constexpr (std::is_arithmetic_v<std::decay_t<decltype(v)>>) {
                        return std::isfinite(v);
                    } else {
                        return std::isfinite(v[0]) && std::isfinite(v[1]) && std::isfinite(v[2]);
                    }
                };
                if (std::all_of(values.cbegin(), values.cend(), finite)) {
                    if (std::all_of(values.cbegin(), values.cend(),
                                    [&](const auto &v) { return v == values.cdata()[0]; })) {
                        return;
                    }
                    const auto t = attr.GetInterpolation();
                    if (mesh && t == pxr::UsdGeomTokens->uniform) {
                        domain = DisplayDomain::face;
                        return;
                    }
                    if (mesh && (t == pxr::UsdGeomTokens->vertex || t == pxr::UsdGeomTokens->varying)) {
                        domain = DisplayDomain::point;
                        return;
                    }
                    if (mesh && t == pxr::UsdGeomTokens->faceVarying) {
                        domain = DisplayDomain::corner;
                        return;
                    }
                }
            }
            values.clear();
            out.diagnostics.emplace_back(prim.GetPath().GetString() +
                " cannot use invalid or unsupported primvars:" + name + " on unbound geometry");
        };
        read("displayColor", data.color, data.rgb_domain);
        read("displayOpacity", data.opacity, data.alpha_domain);
        if (data.color.empty() && data.opacity.empty()) return default_mat_id;
        const auto rgba = data.get(0, 0, 0);
        PbrMaterialParams pbr;
        pbr.name = mesh ? "UsdMeshDisplayColor" : "UsdCurveDisplayColor";
        const bool varying_rgb = data.rgb_domain != DisplayDomain::constant;
        const bool varying_alpha = data.alpha_domain != DisplayDomain::constant;
        pbr.base_color = varying_rgb ? Vec3f{.5f, .5f, .5f} : Vec3f{rgba.x, rgba.y, rgba.z};
        pbr.alpha = varying_alpha ? 1.f : rgba.w;
        auto material = dmb.build_pbr(pbr);
        if (varying_rgb || varying_alpha) {
            auto &g = material.shader;
            const auto id = g.root(ShaderDomain::surface)->node;
            const auto vc = g.add_node(node_type::vertex_color, "Display");
            static_cast<void>(g.set_property(vc, "Layer Name", SocketValue::string(display_layer)));
            if (varying_rgb) static_cast<void>(g.connect({vc, "Color"}, id, "BaseColor"));
            if (varying_alpha) static_cast<void>(g.connect({vc, "Alpha"}, id, "Alpha"));
            display_data.insert_or_assign(prim.GetPath(), std::move(data));
        }
        const auto signature = canonical_material_signature(material);
        if (const auto it = lowered_material_cache.find(signature);
            it != lowered_material_cache.end()) { return it->second; }
        const contract::MaterialId id{_next_id++};
        material_partition_eligible[id.value] = is_material_partition_eligible(material);
        delta.emplace<contract::UpsertMaterial>(id, std::move(material));
        lowered_material_cache.emplace(signature, id);
        ++out.stats.emitted_materials;
        return id;
    };
    auto resolve_bound_material = [&](const pxr::UsdPrim &prim,
                                      MaterialRead *prepared = nullptr,
                                      const pxr::UsdPrim &binding = {}) -> ResolvedBoundMaterial {
        const auto material_timer = profile.measure(profile.material);
        // Subsets resolve their own composed binding, but the parent mesh owns UVs
        // and shader input primvars.
        const auto bound = prepared ? prepared->bound : bind_material(binding ? binding : prim);
        if (debug_mat_id) {
            const std::string ppath = prim.GetPath().GetString();
            const std::string mpath =
                bound ? bound.GetPrim().GetPath().GetString() : std::string{};
            if (to_lower_ascii(ppath).find(debug_material_match) != std::string::npos ||
                to_lower_ascii(mpath).find(debug_material_match) != std::string::npos) {
                return {*debug_mat_id, {}};
            }
        }
        if (!bound) {
            if (options.strict) {
                const auto target_prim = binding ? binding : prim;
                record_strict_failure(
                    "Strict mode rejected unbound material fallback at '" +
                    target_prim.GetPath().GetString() + "'");
            }
            return {unbound_display_material(prim), {}};
        }
        const std::string mat_path = bound.GetPrim().GetPath().GetString();
        UsdShaderNetwork local_net;
        const UsdShaderNetwork *base_network = nullptr;
        MeshInputs overrides;
        std::string ov_sig;
        bool is_ri_surface = false;
        if (prepared) {
            if (!prepared->graph) {
                record_strict_failure("Material '" + mat_path + "' has no supported surface or volume shader");
                return {default_mat_id, {}};
            }
            base_network = prepared->graph;
            is_ri_surface = base_network_is_ri[mat_path];
            overrides = std::move(prepared->inputs);
            ov_sig = std::move(prepared->signature);
        } else if (profile.fast) {
            const auto [it, inserted] = base_networks.try_emplace(mat_path);
            if (inserted) {
                if (!extract_usd_shader_network(sample,
                        bound, nullptr, stage_dir, it->second, ov_sig, unknown_shaders, profile,
                        &is_ri_surface, options.material_purpose)) {
                    base_networks.erase(it);
                    record_strict_failure("Material '" + mat_path + "' has no supported surface or volume shader");
                    return {default_mat_id, {}};
                }
                base_network_is_ri[mat_path] = is_ri_surface;
            } else {
                ++profile.network_hits;
                is_ri_surface = base_network_is_ri[mat_path];
            }
            base_network = &it->second;
            read_mesh_overrides(sample, prim, stage_dir, *base_network, ov_sig, profile,
                [&](const std::string &base, UsdShaderInput ov) {
                    overrides.emplace_back(base, std::move(ov));
                });
        } else if (!extract_usd_shader_network(sample,
                       bound, &prim, stage_dir, local_net, ov_sig, unknown_shaders, profile,
                       &is_ri_surface, options.material_purpose)) {
            record_strict_failure("Material '" + mat_path + "' has no supported surface or volume shader");
            return {default_mat_id, {}};
        }
        const std::string cache_key = mat_path + ov_sig;
        if (const auto it = material_cache.find(cache_key);
            it != material_cache.end()) {
            if (profile.active) { ++profile.material_hits; }
            const auto dit = material_disp_cache.find(cache_key);
            const auto rit = material_is_ri_cache.find(cache_key);
            return {it->second,
                    dit != material_disp_cache.end() ? dit->second : PtexDisplacementSpec{},
                    rit != material_is_ri_cache.end() ? rit->second : is_ri_surface};
        }
        if (base_network && !overrides.empty()) {
            local_net = *base_network;
            ++profile.network_copies;
            for (auto &[key, input] : overrides) {
                local_net.material_inputs.insert_or_assign(key, std::move(input));
            }
            base_network = nullptr;
        }
        const UsdShaderNetwork &net = base_network ? *base_network : local_net;
        const PtexDisplacementSpec disp_spec =
            extract_displacement_spec_from_network(net, stage_dir);
        material_disp_cache.emplace(cache_key, disp_spec);
        material_is_ri_cache.emplace(cache_key, is_ri_surface);
        const UsdMaterialLowerOptions lower_opts{
            .enable_ptex_textures = options.enable_ptex_textures,
            .meters_per_unit = _space.meters_per_unit,
            .albedo_only_override = options.albedo_only_override,
            .raw_ptex_only_override = options.raw_ptex_only_override,
            .strict = options.strict,
            .stage_y_up = (_space.up_axis == UsdUpAxis::y),
            .exr_color_space = options.exr_color_space,
            .multiply_baked_occlusion = options.multiply_baked_occlusion,
            .open_pbr_thin_scattering = options.open_pbr_thin_scattering,
            .resolve_uv_texture = [&](std::string_view asset, contract::ImageColorSpace cs, Vec4f value) {
                return resolve_image_asset_impl(asset, cs, false, value);
            }};
        auto res = [&] {
            const auto lowering_timer = profile.measure(profile.lowering);
            auto result = usd_mat_fe.lower(net, resolve_image_asset, lower_opts);
            if (!result.ok() && !options.strict) {
                auto recovered = net;
                if (recover_empty_preview_inputs(recovered, stage, sample, out.diagnostics)) {
                    return usd_mat_fe.lower(recovered, resolve_image_asset, lower_opts);
                }
            }
            return result;
        }();
        if (!options.dump_material_substr.empty()) {
            const std::string ppath = prim.GetPath().GetString();
            const std::string sub = to_lower_ascii(options.dump_material_substr);
            if ((to_lower_ascii(mat_path).find(sub) != std::string::npos ||
                 to_lower_ascii(ppath).find(sub) != std::string::npos) &&
                dumped_material_keys.insert(cache_key).second) {
                std::cout << "[MaterialDump] prim=" << ppath
                          << " mat=" << mat_path
                          << " key=" << cache_key << '\n';
                std::cout << "  USD material_inputs+overrides ("
                          << net.material_inputs.size() << "):\n";
                for (const auto &[iname, iobj] : net.material_inputs) {
                    std::cout << "    " << iname;
                    if (iobj.connection) {
                        std::cout << " -> " << iobj.connection->node << "."
                                  << iobj.connection->output;
                    }
                    if (iobj.value) {
                        std::cout << " = " << signature_of_value(*iobj.value);
                    }
                    std::cout << '\n';
                }
                if (net.surface_output) {
                    std::cout << "  USD surface_output -> " << net.surface_output->node
                              << "." << net.surface_output->output << '\n';
                }
                for (const auto &un : net.nodes) {
                    std::cout << "  USD node '" << un.name << "' id=" << un.shader_id << '\n';
                    for (const auto &[ik, iv] : un.inputs) {
                        std::cout << "    in " << ik;
                        if (iv.connection) {
                            std::cout << " -> " << iv.connection->node << "."
                                      << iv.connection->output;
                        }
                        if (iv.value) {
                            std::cout << " = " << signature_of_value(*iv.value);
                        }
                        std::cout << '\n';
                    }
                }
                if (res.ok() && res.material) {
                    const auto &m = *res.material;
                    std::cout << "  Lowered MaterialDesc name='" << m.name
                              << "' transparent_shadow="
                              << (m.use_transparent_shadow ? "true" : "false")
                              << " disp_method="
                              << static_cast<int>(m.displacement_method) << '\n';
                    if (const auto r = m.shader.root(ShaderDomain::surface)) {
                        std::cout << "  Surface root: node#" << r->node.value
                                  << "." << r->socket << '\n';
                    }
                    for (const auto &sn : m.shader.nodes()) {
                        std::cout << "  ShaderNode #" << sn.id.value
                                  << " type=" << sn.type
                                  << " label='" << sn.label << "'\n";
                        for (const auto &[pk, pv] : sn.properties) {
                            std::cout << "    prop " << pk << " = "
                                      << format_socket_value(pv) << '\n';
                        }
                        for (const auto &[sk, sb] : sn.inputs) {
                            std::cout << "    in " << sk;
                            if (sb.source) {
                                std::cout << " <- #" << sb.source->node.value
                                          << "." << sb.source->socket;
                            }
                            if (sb.value) {
                                std::cout << " = " << format_socket_value(*sb.value);
                            }
                            std::cout << '\n';
                        }
                    }
                } else {
                    std::cout << "  Lower failed.\n";
                }
            }
        }
        if (!res.ok()) {
            if (options.strict) {
                strict_material_failed = true;
            }
            for (const auto &d : res.diagnostics) {
                if (out.diagnostics.size() < 64u || options.strict) {
                    out.diagnostics.push_back(
                        "Material '" + mat_path + "': " + d.message);
                }
            }
            material_cache.emplace(cache_key, default_mat_id);
            return {default_mat_id, disp_spec, is_ri_surface};
        }
        const std::string mat_sig = canonical_material_signature(*res.material);
        if (const auto lit = lowered_material_cache.find(mat_sig);
            lit != lowered_material_cache.end()) {
            const contract::MaterialId existing_mid = lit->second;
            _material_ids.try_emplace(mat_path, existing_mid);
            material_cache.emplace(cache_key, existing_mid);
            return {existing_mid, disp_spec, is_ri_surface};
        }
        const contract::MaterialId mid{_next_id++};
        for (const auto &node : res.material->shader.nodes()) {
            if (node.type == compiler::node_type::uv_map ||
                node.type == compiler::node_type::normal_map) {
                const auto a = node.properties.find("Attribute");
                if (a != node.properties.end()) {
                    const auto *name = std::get_if<std::string>(&a->second.value);
                    if (name && !name->empty() && *name != "st") {
                        material_uv_names[mid.value].insert(*name);
                    }
                }
            }
            const auto image = node.properties.find("Image");
            if (image == node.properties.end()) continue;
            const auto *id = std::get_if<std::uint64_t>(&image->second.value);
            if (!id) continue;
            if (const auto it = ptex_image_paths.find(*id); it != ptex_image_paths.end()) {
                material_ptex_paths[mid.value].push_back(it->second);
            }
        }
        material_partition_eligible[mid.value] =
            is_material_partition_eligible(*res.material);
        if (res.material->shader.root(contract::ShaderDomain::volume).has_value()) {
            volume_materials.insert(mid.value);
        }
        delta.emplace<contract::UpsertMaterial>(mid, std::move(*res.material));
        lowered_material_cache.emplace(mat_sig, mid);
        _material_ids.try_emplace(mat_path, mid);
        material_cache.emplace(cache_key, mid);
        ++out.stats.emitted_materials;
        return {mid, disp_spec, is_ri_surface};
    };

    struct PtexCacheGuard {
        void *ptr{nullptr};
        ~PtexCacheGuard() {
#ifdef PSYCLES_HAS_PTEX
            if (ptr != nullptr) {
                static_cast<Ptex::PtexCache *>(ptr)->release();
                ptr = nullptr;
            }
#endif
        }
    } disp_ptex_cache_guard;
#ifdef PSYCLES_HAS_PTEX
    if (options.enable_displacement) {
        disp_ptex_cache_guard.ptr =
            Ptex::PtexCache::create(32, 128ull * 1024ull * 1024ull, false);
    }
#endif

    std::unordered_map<std::string, contract::GeometryId> prototype_geometries;
    std::unordered_map<std::string, ProtoGroup> proto_groups;
    // OpenUSD's generated prototype names can change between stage opens.
    // Assign runtime geometry/instance indices in authored traversal order.
    // Element pointers survive unordered_map rehashes, and no group is erased.
    std::vector<ProtoGroup *> prototype_order;
    std::map<MergeBucketKey, std::vector<MeshBucket>> merge_buckets;
    std::uint64_t subdiv_added_tris = 0u;

#ifdef PSYCLES_HAS_PTEX
    // A square Ptex face per original quad proves a mesh-local face domain
    // only when the file contains exactly this mesh's complete set of faces.
    // Non-quad Catmull-Clark faces have one Ptex subface per corner instead.
    std::map<std::filesystem::path, int> whole_quad_face_counts;
    auto whole_quad_face_count = [&](const std::filesystem::path &path) {
        auto [it, inserted] = whole_quad_face_counts.try_emplace(path, 0);
        if (inserted) {
            Ptex::String error;
            Ptex::PtexPtr<Ptex::PtexTexture> tex(
                Ptex::PtexTexture::open(path.string().c_str(), error, false));
            if (tex && tex->meshType() == Ptex::mt_quad) {
                const int n = tex->numFaces();
                int i = 0;
                while (i < n && !tex->getFaceInfo(i).isSubface()) ++i;
                if (i == n) it->second = n;
            }
        }
        return it->second;
    };
#endif

    struct FaceBinding {
        pxr::UsdGeomSubset subset;
        contract::MaterialId material;
    };
    struct MeshReport {
        UsdLoadProfile::Metric timing{};
        AdaptiveSubdivisionStats subdivision{};
        std::vector<std::string> diagnostics;
        std::size_t protected_meshes{}, rejected{};
        bool bad_subset{};
    };
    bool bad_subset = false;
    const auto subset_error = [&](const pxr::UsdPrim &prim, const char *reason,
                                  MeshReport *report = nullptr) {
        auto &messages = report ? report->diagnostics : out.diagnostics;
        messages.emplace_back("USD materialBind at " + prim.GetPath().GetString() + ": " + reason);
        (report ? report->bad_subset : bad_subset) = true;
    };
    const auto resolve_face_bindings = [&](const pxr::UsdPrim &prim, const ResolvedBoundMaterial &parent) {
        std::vector<FaceBinding> result;
        if (prim.GetFilteredChildren(pxr::UsdTraverseInstanceProxies()).empty()) { return result; }
        auto api = pxr::UsdShadeMaterialBindingAPI(prim);
        for (const auto &subset : api.GetMaterialBindSubsets()) {
            pxr::TfToken element;
            sample.attribute(subset.GetElementTypeAttr(), &element);
            if (element != pxr::UsdGeomTokens->face) {
                subset_error(subset.GetPrim(), "only face subsets are supported for mesh materials");
                continue;
            }
            const auto material = resolve_bound_material(prim, nullptr, subset.GetPrim());
            const auto &a = parent.disp, &b = material.disp;
            if (options.enable_displacement && (a.enabled || b.enabled) &&
                (a.enabled != b.enabled || a.amount != b.amount || a.remap_mode != b.remap_mode ||
                 a.center != b.center || a.height != b.height || a.depth != b.depth ||
                 !std::equal(a.multiply_terms.begin(), a.multiply_terms.end(),
                             b.multiply_terms.begin(), b.multiply_terms.end(),
                             [](const auto &x, const auto &y) { return x.ptex_path == y.ptex_path; }))) {
                subset_error(subset.GetPrim(), "independent displacement on a face subset is unsupported");
            }
            result.push_back({subset, material.id});
        }
        return result;
    };

    // Most meshes have one shaded set and some have large, unused preview
    // charts. Only retain explicit lookups, including those on face subsets.
    const auto requested_uvs = [&](contract::MaterialId material,
                                   const std::vector<FaceBinding> &bindings) {
        std::set<std::string> names;
        const auto collect = [&](contract::MaterialId id) {
            const auto it = material_uv_names.find(id.value);
            if (it != material_uv_names.end()) names.insert(it->second.begin(), it->second.end());
        };
        collect(material);
        for (const auto &b : bindings) collect(b.material);
        return names;
    };
    using NamedUVs = std::map<std::string, MeshUV>;
    const auto named_uvs = [&](const pxr::UsdGeomPrimvarsAPI &api, contract::MaterialId material,
                               const std::vector<FaceBinding> &bindings) {
        NamedUVs result;
        for (const auto &name : requested_uvs(material, bindings)) {
            const auto primvar = api.GetPrimvar(pxr::TfToken{name});
            result.emplace(name, read_mesh_uv(sample, primvar, options.adaptive_subdivision));
        }
        return result;
    };
    const auto uv_key = [&](contract::MaterialId material, const std::vector<FaceBinding> &bindings) {
        std::string suffix;
        for (const auto &name : requested_uvs(material, bindings)) suffix += "|uv=" + name;
        return suffix;
    };

    const char *mesh_setting = std::getenv("PSYCLES_USD_PARALLEL_MESHES");
    const auto mesh_batch_size = std::min<std::size_t>(psycles::default_parallel_threads(), 16u);
    const bool parallel_meshes = options.adaptive_subdivision && mesh_batch_size > 1u &&
        (!mesh_setting || std::string_view{mesh_setting} != "0");

    const auto independent_domain = [&](contract::MaterialId material,
                                        const std::vector<FaceBinding> &bindings,
                                        const PtexDisplacementSpec &disp) {
        return !material_ptex_paths.contains(material.value) &&
               std::none_of(bindings.begin(), bindings.end(), [&](const auto &binding) {
                   return material_ptex_paths.contains(binding.material.value);
               }) &&
               !(options.enable_displacement && disp.enabled);
    };

    auto convert_mesh_data = [&](const pxr::UsdGeomMesh &mesh_prim,
                                 const Mat4f *bake_transform,
                                 const Mat4f &world_for_size,
                                 contract::MaterialId mat_id,
                                 const PtexDisplacementSpec &disp_spec,
                                 const std::vector<FaceBinding> &bindings,
                                 contract::TriangleMeshDesc &dst_mesh,
                                 bool is_pi_prototype = false,
                                 MeshReport *report = nullptr,
                                 std::span<const Mat4f> extra_placements = {},
                                 std::optional<int> forced_uniform_subdiv_level = std::nullopt) -> bool {
        const auto mesh_timer = profile.measure(report ? report->timing : profile.mesh);
        pxr::VtArray<pxr::GfVec3f> points;
        if (!sample.attribute(mesh_prim.GetPointsAttr(), &points) ||
            points.empty()) {
            return false;
        }
        pxr::VtArray<int> counts;
        pxr::VtArray<int> indices;
        if (!sample.attribute(mesh_prim.GetFaceVertexCountsAttr(), &counts) ||
            !sample.attribute(mesh_prim.GetFaceVertexIndicesAttr(), &indices) ||
            counts.empty() || indices.empty()) {
            return false;
        }

        pxr::TfToken orient = pxr::UsdGeomTokens->rightHanded;
        sample.attribute(mesh_prim.GetOrientationAttr(), &orient);
        const bool is_left_handed =
            (orient == pxr::UsdGeomTokens->leftHanded);

        pxr::TfToken subdiv_scheme = pxr::UsdGeomTokens->catmullClark;
        sample.attribute(mesh_prim.GetSubdivisionSchemeAttr(), &subdiv_scheme);
        const bool is_catmull_clark =
            (subdiv_scheme == pxr::UsdGeomTokens->catmullClark);

        // Read optional Ptex face offsets.
        const pxr::UsdGeomPrimvarsAPI pv_api(mesh_prim);
        pxr::VtArray<int> ptex_offsets;
        int single_ptex_offset = 0;
        bool has_ptex_offsets = false;
        bool has_single_ptex_offset = false;
        // The Glimpse user-data primvar and ptexFaceOffset name the same
        // domain. Select one source before resolving mesh-local Ptex files.
        // An explicit face table already contains absolute face numbers.
        const auto read_faces = [&](const pxr::UsdGeomPrimvar &pv, bool allow_base) {
            if (!pv || !pv.HasValue()) { return false; }
            if (allow_base && pv.GetTypeName() == pxr::SdfValueTypeNames->Int) {
                has_single_ptex_offset = sample.primvar(pv, &single_ptex_offset);
                return has_single_ptex_offset;
            }
            if (pv.GetTypeName() != pxr::SdfValueTypeNames->IntArray) { return false; }
            const bool read = pv.IsIndexed()
                ? sample.flattened(pv, &ptex_offsets)
                : sample.primvar(pv, &ptex_offsets);
            if (!read || ptex_offsets.empty()) { return false; }
            if (allow_base && ptex_offsets.size() == 1u &&
                pv.GetInterpolation() == pxr::UsdGeomTokens->constant) {
                single_ptex_offset = ptex_offsets.front();
                has_single_ptex_offset = true;
            } else {
                has_ptex_offsets = true;
            }
            return true;
        };
        static const pxr::TfToken offset_name("ptexFaceOffset");
        static const pxr::TfToken index_name("ptexFaceIndex");
        static const pxr::TfToken glimpse_offset("glimpse:userData:ptexFaceIndexOffset");
        if (!read_faces(pv_api.GetPrimvar(offset_name), true) &&
            !read_faces(pv_api.GetPrimvar(index_name), false)) {
            read_faces(pv_api.FindPrimvarWithInheritance(glimpse_offset), true);
        }
        bool transpose_ptex_uvs = false;
#ifdef PSYCLES_HAS_PTEX
        if (!report && !has_ptex_offsets && (single_ptex_offset > 0 || is_left_handed) &&
            std::all_of(counts.begin(), counts.end(), [](int n) { return n == 4; })) {
            // Some USD packages retain the original shared-atlas scalar on a
            // mesh whose bound Ptex files were split out into local face order.
            // Choose the address space before this source mesh is subdivided,
            // split into chunks, or merged with other independently bound meshes.
            bool local = false;
            bool other = false;
            bool all_files_reversed = is_left_handed;
            auto check_file = [&](const std::filesystem::path &path) {
                if (static_cast<std::size_t>(whole_quad_face_count(path)) != counts.size()) {
                    other = true;
                    return;
                }
                local = true;
                if (all_files_reversed) {
                    // A flipped USD winding alone says nothing about texel order.
                    // Disney's left-handed mesh variants sometimes reverse the
                    // corners around vertex zero relative to the Ptex metadata.
                    Ptex::String error;
                    Ptex::PtexPtr<Ptex::PtexTexture> tex(
                        Ptex::PtexTexture::open(path.string().c_str(), error, false));
                    Ptex::PtexPtr<Ptex::PtexMetaData> meta(tex ? tex->getMetaData() : nullptr);
                    const std::int32_t *vertices = nullptr;
                    int n = 0;
                    if (meta) meta->getValue("PtexFaceVertIndices", vertices, n);
                    all_files_reversed = vertices && n > 0 &&
                        static_cast<std::size_t>(n) == indices.size() &&
                        indices.size() == 4u * counts.size() &&
                        !std::equal(indices.begin(), indices.end(), vertices);
                    for (std::size_t i = 0; all_files_reversed && i < indices.size(); i += 4u) {
                        all_files_reversed = vertices[i] == indices[i] &&
                            vertices[i + 1u] == indices[i + 3u] &&
                            vertices[i + 2u] == indices[i + 2u] &&
                            vertices[i + 3u] == indices[i + 1u];
                    }
                }
            };
            const auto check_material = [&](contract::MaterialId id) {
                if (const auto it = material_ptex_paths.find(id.value);
                    it != material_ptex_paths.end()) {
                    for (const auto &path : it->second) check_file(path);
                }
            };
            check_material(mat_id);
            for (const auto &binding : bindings) { check_material(binding.material); }
            if (options.enable_displacement && disp_spec.enabled) {
                for (const auto &term : disp_spec.multiply_terms) check_file(term.ptex_path);
            }
            if (local && !other) {
                single_ptex_offset = 0;
                transpose_ptex_uvs = all_files_reversed;
            } else if (local) {
                out.diagnostics.push_back(
                    "Conflicting bound Ptex face domains at " + mesh_prim.GetPath().GetString() +
                    "; preserving the authored Ptex face offset");
            }
        }
#endif
        std::vector<std::uint32_t> face_ptex_ids(counts.size());
        for (std::size_t f = 0u; f < counts.size(); ++f) {
            if (has_ptex_offsets && f < ptex_offsets.size()) {
                face_ptex_ids[f] =
                    static_cast<std::uint32_t>(std::max(ptex_offsets[f], 0));
            } else if (has_single_ptex_offset) {
                face_ptex_ids[f] =
                    static_cast<std::uint32_t>(std::max(single_ptex_offset, 0)) +
                    static_cast<std::uint32_t>(f);
            } else {
                face_ptex_ids[f] = static_cast<std::uint32_t>(f);
            }
        }

        // Read optional normals: prefer `primvars:normals` (with ComputeFlattened
        // for indexed faceVarying/vertex primvars), then fallback to `normals` attr.
        pxr::VtArray<pxr::GfVec3f> src_normals;
        pxr::TfToken normals_interp = pxr::UsdGeomTokens->faceVarying;
        if (const auto pv_n = pv_api.GetPrimvar(pxr::TfToken("normals"));
            pv_n && pv_n.HasAuthoredValue()) {
            if (sample.flattened(pv_n, &src_normals) &&
                !src_normals.empty()) {
                normals_interp = pv_n.GetInterpolation();
            } else {
                src_normals.clear();
            }
        }
        if (src_normals.empty() &&
            mesh_prim.GetNormalsAttr().HasAuthoredValue() &&
            sample.attribute(mesh_prim.GetNormalsAttr(), &src_normals) &&
            !src_normals.empty()) {
            normals_interp = mesh_prim.GetNormalsInterpolation();
        }
        const bool normals_constant =
            !src_normals.empty() && normals_interp == pxr::UsdGeomTokens->constant;
        const bool normals_uniform =
            !src_normals.empty() &&
            normals_interp == pxr::UsdGeomTokens->uniform &&
            src_normals.size() >= counts.size();
        const bool normals_point =
            !src_normals.empty() &&
            src_normals.size() == points.size() &&
            (normals_interp == pxr::UsdGeomTokens->vertex ||
             normals_interp == pxr::UsdGeomTokens->varying);
        const bool normals_corner =
            !src_normals.empty() &&
            normals_interp == pxr::UsdGeomTokens->faceVarying &&
            src_normals.size() == indices.size();
        const bool has_authored_normals =
            normals_constant || normals_uniform || normals_point || normals_corner;

        const auto &[src_uvs, st_indices, authored_st_indices, st_interp] =
            read_default_mesh_uv(sample, pv_api, options.adaptive_subdivision);
        const bool uvs_point =
            !src_uvs.empty() && src_uvs.size() == points.size() &&
            st_indices.empty() &&
            (st_interp == pxr::UsdGeomTokens->vertex ||
             st_interp == pxr::UsdGeomTokens->varying);
        const bool uvs_corner =
            !src_uvs.empty() && !uvs_point &&
            ((!st_indices.empty() && st_indices.size() == indices.size()) ||
             src_uvs.size() == indices.size());

        // Evaluate a second chart only when requested by the material. All
        // secondary layers are stored on corners, including point inputs.
        const auto requested = named_uvs(pv_api, mat_id, bindings);
        std::vector<std::vector<Vec2f>> charts;
        std::vector<SubdivisionUV> additional;
        std::vector<std::vector<Vec2f> *> destinations;
        for (const auto &[name, uv] : requested) {
            auto corners = expand_mesh_uv(uv, points.size(), counts, indices);
            if (corners.empty()) {
                auto &messages = report ? report->diagnostics : out.diagnostics;
                messages.push_back(mesh_prim.GetPath().GetString() +
                    ": missing or invalid mesh UV primvars:" + name);
                continue;
            }
            auto &layer = dst_mesh.uv_layers[name];
            layer.domain = MeshAttributeDomain::corner;
            destinations.push_back(&layer.values);
            auto &chart = charts.emplace_back(std::move(corners));
            SubdivisionUV attr{chart, {}};
            if (uv.interpolation == pxr::UsdGeomTokens->vertex) {
                attr.domain = SubdivisionUV::Domain::vertex;
            } else if (uv.interpolation == pxr::UsdGeomTokens->varying) {
                attr.domain = SubdivisionUV::Domain::varying;
            } else if (uv.interpolation == pxr::UsdGeomTokens->faceVarying) {
                attr.indices = uv.indices.empty() ? uv.face_varying_indices : uv.indices;
            }
            additional.push_back(attr);
        }
        const auto emit_charts = [&](const auto &values, std::size_t a, std::size_t b, std::size_t c) {
            for (std::size_t i = 0; i < values.size(); ++i) {
                auto &dst = *destinations[i];
                dst.push_back(values[i][a]);
                dst.push_back(values[i][b]);
                dst.push_back(values[i][c]);
            }
        };

        constexpr std::size_t kMaxSubdivCageFaces = 100000u;
        constexpr std::uint64_t kAutoSubdivMacroBudgetTris = 12000000ull;
        constexpr std::uint64_t kAutoSubdivMaxAddedTris = 20000000ull;
        const std::size_t n_faces = counts.size();
        // A refinement budget may select level zero. It must not turn off
        // the authored displacement at that level, even for dense cages.
        const bool mesh_has_disp = options.enable_displacement && disp_spec.enabled;
        auto compute_world_bbox_diag = [&]() -> float {
            Vec3f bmin{points[0][0], points[0][1], points[0][2]};
            Vec3f bmax = bmin;
            for (std::size_t i = 1u; i < points.size(); ++i) {
                bmin.x = std::min(bmin.x, points[i][0]);
                bmin.y = std::min(bmin.y, points[i][1]);
                bmin.z = std::min(bmin.z, points[i][2]);
                bmax.x = std::max(bmax.x, points[i][0]);
                bmax.y = std::max(bmax.y, points[i][1]);
                bmax.z = std::max(bmax.z, points[i][2]);
            }
            const float dx = bmax.x - bmin.x;
            const float dy = bmax.y - bmin.y;
            const float dz = bmax.z - bmin.z;
            auto col_len = [&](std::size_t c) noexcept {
                const float x = world_for_size.elements[c * 4u + 0u];
                const float y = world_for_size.elements[c * 4u + 1u];
                const float z = world_for_size.elements[c * 4u + 2u];
                return std::sqrt(x * x + y * y + z * z);
            };
            const float sx = dx * col_len(0u);
            const float sy = dy * col_len(1u);
            const float sz = dz * col_len(2u);
            return std::sqrt(sx * sx + sy * sy + sz * sz);
        };

        // Point-instancer prototypes have a separate nested transform path.
        // A quad limit patch has a single Ptex chart. Non-quad Ptex faces
        // require the subface parameterization used by uniform refinement.
        const bool displaced_quads = mesh_has_disp &&
            std::all_of(counts.begin(), counts.end(), [](int n) { return n == 4; });
        const bool adaptive = options.adaptive_subdivision && is_catmull_clark && !is_pi_prototype &&
            (displaced_quads || independent_domain(mat_id, bindings, disp_spec));
        if (options.adaptive_subdivision && is_catmull_clark && !adaptive) {
            ++(report ? report->protected_meshes : subdivision_protected);
        }
        int eff_subdiv_level = 0;
        if (is_catmull_clark) {
            if (forced_uniform_subdiv_level.has_value()) {
                eff_subdiv_level = std::clamp(*forced_uniform_subdiv_level, 0, 4);
            } else if (options.subdiv_level >= 0) {
                eff_subdiv_level = std::clamp(options.subdiv_level, 0, 3);
            } else if (const auto level = authored_uniform_level(mesh_prim.GetPrim())) {
                eff_subdiv_level = *level;
            } else if (n_faces <= kMaxSubdivCageFaces &&
                       (!is_pi_prototype || mesh_has_disp)) {
                const float world_diag_m = compute_world_bbox_diag();
                const float approx_face_m =
                    world_diag_m /
                    std::sqrt(std::max(static_cast<float>(n_faces), 1.0f));
                const bool is_macro_coarse = (approx_face_m >= 0.40f);
                if (is_macro_coarse) {
                    if (mesh_has_disp) {
                        eff_subdiv_level = (n_faces <= 35000u) ? 2 : 1;
                    } else {
                        eff_subdiv_level = (n_faces <= 16000u) ? 2 : (n_faces <= 60000u ? 1 : 0);
                    }
                } else if ((mesh_has_disp || approx_face_m >= 0.12f) &&
                           world_diag_m >= 0.5f && n_faces <= 12000u) {
                    eff_subdiv_level = 1;
                }
                // Adaptive faces use an independent rate. The fixed-mode
                // budget is sequential and must never be charged by workers.
                if (!adaptive && eff_subdiv_level > 0) {
                    auto est_added_tris = [&](int lv) noexcept -> std::uint64_t {
                        if (lv <= 0) return 0ull;
                        return (static_cast<std::uint64_t>(n_faces) * 2ull) *
                               ((1ull << (2u * static_cast<unsigned>(lv))) - 1ull);
                    };
                    const std::uint64_t cap = is_macro_coarse
                                                  ? kAutoSubdivMaxAddedTris
                                                  : (kAutoSubdivMaxAddedTris -
                                                     std::min(kAutoSubdivMacroBudgetTris,
                                                              kAutoSubdivMaxAddedTris));
                    while (eff_subdiv_level > 0 &&
                           subdiv_added_tris + est_added_tris(eff_subdiv_level) > cap) {
                        --eff_subdiv_level;
                    }
                    subdiv_added_tris += est_added_tris(eff_subdiv_level);
                }
            }
        }
        const bool has_authored_creases_or_corners =
            (n_faces <= kMaxSubdivCageFaces) &&
            (mesh_prim.GetCreaseIndicesAttr().HasAuthoredValue() ||
             mesh_prim.GetCornerIndicesAttr().HasAuthoredValue());
        const bool use_catmull_clark =
            is_catmull_clark &&
            (eff_subdiv_level > 0 || mesh_has_disp ||
             (!options.flat_cage && !has_authored_normals && has_authored_creases_or_corners));

        const auto *display = find_display(mesh_prim.GetPrim());
        MeshAttribute<Vec4f> *display_out = nullptr;
        if (display) {
            display_out = &dst_mesh.color_attributes[display_layer];
            display_out->domain = MeshAttributeDomain::corner;
            auto &messages = report ? report->diagnostics : out.diagnostics;
            const auto validate = [&](DisplayDomain d, std::size_t count, const char *name) {
                if (d == DisplayDomain::constant) return;
                const auto expected = d == DisplayDomain::face ? n_faces :
                                      d == DisplayDomain::point ? points.size() : indices.size();
                if (count != expected || ((use_catmull_clark || adaptive) && d != DisplayDomain::face)) {
                    messages.emplace_back(mesh_prim.GetPath().GetString() +
                        " invalid domain size or unsupported subdivided primvars:" + name);
                }
            };
            validate(display->rgb_domain, display->color.size(), "displayColor");
            validate(display->alpha_domain, display->opacity.size(), "displayOpacity");
        }

        // Keep one slot per subset until instance overrides are resolved. Two
        // identical bindings on the first placement may differ on the next.
        dst_mesh.material_slots.push_back(mat_id);
        std::vector<std::uint32_t> face_slots;
        if (!bindings.empty()) {
            face_slots.resize(n_faces);
            for (const auto &binding : bindings) {
                const auto slot = static_cast<std::uint32_t>(dst_mesh.material_slots.size());
                dst_mesh.material_slots.push_back(binding.material);
                pxr::VtIntArray faces;
                if (!sample.attribute(binding.subset.GetIndicesAttr(), &faces)) {
                    subset_error(binding.subset.GetPrim(), "missing face indices", report);
                    return false;
                }
                for (const int face : faces) {
                    if (face < 0 || static_cast<std::size_t>(face) >= n_faces || face_slots[face] != 0u) {
                        subset_error(binding.subset.GetPrim(), "overlapping or out-of-range face index", report);
                        return false;
                    }
                    face_slots[face] = slot;
                }
            }
            const auto family = pxr::UsdShadeMaterialBindingAPI(mesh_prim.GetPrim()).GetMaterialBindSubsetsFamilyType();
            if (family == pxr::UsdGeomTokens->partition &&
                std::find(face_slots.begin(), face_slots.end(), 0u) != face_slots.end()) {
                if (options.strict) {
                    subset_error(mesh_prim.GetPrim(), "incomplete face partition", report);
                    return false;
                }
                auto &messages = report ? report->diagnostics : out.diagnostics;
                if (messages.size() < 64u) {
                    messages.emplace_back(
                        "USD materialBind warning at " + mesh_prim.GetPath().GetString() +
                        ": incomplete face partition; unassigned faces use parent material");
                }
            }
        }

        const std::optional<std::array<float, 9u>> nmat =
            bake_transform ? std::optional<std::array<float, 9u>>(
                                 normal_matrix_3x3(*bake_transform))
                           : std::nullopt;
        const bool flip_winding =
            is_left_handed ^
            (bake_transform != nullptr &&
             mat3_determinant_mat4(*bake_transform) < 0.0f);

        auto push_ptex_tri_data = [&](std::uint32_t base_ptex_id,
                                      std::uint32_t tri_in_quad,
                                      Vec2f uv0, Vec2f uv1, Vec2f uv2) {
            if (transpose_ptex_uvs) {
                std::swap(uv0.x, uv0.y);
                std::swap(uv1.x, uv1.y);
                std::swap(uv2.x, uv2.y);
            }
            dst_mesh.triangle_ptex_face_data.push_back(
                (base_ptex_id << 1u) | tri_in_quad);
            dst_mesh.triangle_ptex_face_id.push_back(base_ptex_id);
            dst_mesh.ptex_uv.domain = MeshAttributeDomain::corner;
            dst_mesh.ptex_uv.values.push_back(uv0);
            dst_mesh.ptex_uv.values.push_back(uv1);
            dst_mesh.ptex_uv.values.push_back(uv2);
        };

        auto norm3 = [](Vec3f v) noexcept -> Vec3f {
            const float l2 = v.x * v.x + v.y * v.y + v.z * v.z;
            if (l2 <= 1.0e-20f || !std::isfinite(l2)) return {0.0f, 0.0f, 1.0f};
            const float inv = 1.0f / std::sqrt(l2);
            return {v.x * inv, v.y * inv, v.z * inv};
        };

        if (use_catmull_clark || adaptive) {
            std::vector<Vec3f> raw_pts(points.size());
            for (std::size_t i = 0u; i < points.size(); ++i) {
                raw_pts[i] = {points[i][0], points[i][1], points[i][2]};
            }
            pxr::VtArray<int> crease_indices, crease_lengths, corner_indices;
            pxr::VtArray<float> crease_sharpnesses, corner_sharpnesses;
            pxr::TfToken interp_boundary = pxr::UsdGeomTokens->edgeAndCorner;
            sample.attribute(mesh_prim.GetCreaseIndicesAttr(), &crease_indices);
            sample.attribute(mesh_prim.GetCreaseLengthsAttr(), &crease_lengths);
            sample.attribute(mesh_prim.GetCreaseSharpnessesAttr(), &crease_sharpnesses);
            sample.attribute(mesh_prim.GetCornerIndicesAttr(), &corner_indices);
            sample.attribute(mesh_prim.GetCornerSharpnessesAttr(), &corner_sharpnesses);
            sample.attribute(mesh_prim.GetInterpolateBoundaryAttr(), &interp_boundary);

            std::vector<Vec2f> cage_corner_uvs;
            if (uvs_point || uvs_corner) {
                cage_corner_uvs.resize(indices.size(), Vec2f{});
                for (std::size_t ci = 0u; ci < indices.size(); ++ci) {
                    if (uvs_corner) {
                        const std::size_t uv_idx =
                            !st_indices.empty()
                                ? static_cast<std::size_t>(st_indices[ci])
                                : ci;
                        if (uv_idx < src_uvs.size()) {
                            cage_corner_uvs[ci] = {src_uvs[uv_idx][0], src_uvs[uv_idx][1]};
                        }
                    } else if (uvs_point) {
                        const int vi = indices[ci];
                        if (vi >= 0 && static_cast<std::size_t>(vi) < src_uvs.size()) {
                            const auto &uv = src_uvs[static_cast<std::size_t>(vi)];
                            cage_corner_uvs[ci] = {uv[0], uv[1]};
                        }
                    }
                }
            }

            CatmullClarkInput cc_in;
            cc_in.positions = raw_pts;
            cc_in.face_vertex_counts = counts;
            cc_in.face_vertex_indices = indices;
            cc_in.crease_indices = crease_indices;
            cc_in.crease_lengths = crease_lengths;
            cc_in.crease_sharpnesses = crease_sharpnesses;
            cc_in.corner_indices = corner_indices;
            cc_in.corner_sharpnesses = corner_sharpnesses;
            cc_in.face_ptex_ids = face_ptex_ids;
            cc_in.corner_uvs = cage_corner_uvs;
            cc_in.additional_uvs = additional;
            cc_in.interpolate_boundary = interp_boundary.GetString();
            cc_in.is_left_handed = is_left_handed;
            cc_in.transpose_ptex_uvs = transpose_ptex_uvs;
            cc_in.subdiv_level = eff_subdiv_level;
            cc_in.compute_limit_normals = !options.flat_cage;
            cc_in.flat_cage = options.flat_cage;
            if (mesh_has_disp) {
                cc_in.displacement = disp_spec;
            }
            cc_in.ptex_cache = disp_ptex_cache_guard.ptr;

            CatmullClarkOutput cc_out;
            bool evaluated = false;
#ifdef PSYCLES_USD_WITH_OPENSUBDIV
            if (adaptive) {
                AdaptiveSubdivision config;
                config.view = subdivision_view;
                config.parallel_faces = parallel_meshes && !report;
                config.pixel_error = options.subdivision_pixel_error;
                SubdivisionPolicy policy = subdivision_policy(mesh_prim.GetPrim());
                config.placements = extra_placements.empty()
                    ? std::span{&world_for_size, std::size_t{1}}
                    : extra_placements;
                if (const auto p = mesh_prim.GetPrim(); p.IsInstanceProxy()) {
                    const auto proto = p.GetPrimInPrototype();
                    if (proto) {
                        const auto group = subdivision_instances.find(proto.GetPath().GetString());
                        if (group != subdivision_instances.end()) {
                            config.placements = group->second.placements;
                            policy = group->second.policy;
                        }
                    }
                }
                if (!policy.valid) {
                    ++(report ? report->rejected : subdivision_rejected);
                    auto &messages = report ? report->diagnostics : out.diagnostics;
                    messages.emplace_back("Invalid constant primvars:psycles:subdivision "
                        "offscreen (token auto|adaptive) or minLevel (int 0..14) on " +
                        mesh_prim.GetPath().GetString());
                    return false;
                }
                config.minimum_rate = 1 << policy.minimum_level;
                config.outside_rate = policy.adaptive_outside ? 0 : 1 << eff_subdiv_level;
                pxr::VtArray<int> holes;
                sample.attribute(mesh_prim.GetHoleIndicesAttr(), &holes);
                config.holes = holes;
                pxr::TfToken uv_rule, triangle_rule;
                if (sample.attribute(mesh_prim.GetFaceVaryingLinearInterpolationAttr(), &uv_rule)) {
                    config.face_varying_linear = uv_rule.GetString();
                }
                sample.attribute(mesh_prim.GetTriangleSubdivisionRuleAttr(), &triangle_rule);
                config.smooth_triangles = triangle_rule == pxr::TfToken{"smooth"};
                if (uvs_point) {
                    config.uv_domain = st_interp == pxr::UsdGeomTokens->vertex
                        ? AdaptiveSubdivision::UV::vertex : AdaptiveSubdivision::UV::varying;
                } else if (uvs_corner) {
                    config.uv_indices = st_indices.empty() ? authored_st_indices : st_indices;
                }
                std::string reason;
                auto &stats = report ? report->subdivision : subdivision_stats;
                evaluated = tessellate_catmull_clark(cc_in, config, cc_out, stats, reason);
                if (!evaluated) {
                    ++(report ? report->rejected : subdivision_rejected);
                    auto &messages = report ? report->diagnostics : out.diagnostics;
                    messages.emplace_back("OpenSubdiv failed at " +
                        mesh_prim.GetPath().GetString() + ": " + reason);
                    return false;
                }
            }
#endif
            if (evaluated || subdivide_catmull_clark(cc_in, cc_out)) {
                const std::uint32_t base_vertex =
                    static_cast<std::uint32_t>(dst_mesh.positions.size());
                dst_mesh.positions.reserve(base_vertex + cc_out.positions.size());
                if (bake_transform != nullptr) {
                    for (const auto &pt : cc_out.positions) {
                        dst_mesh.positions.push_back(
                            transform_point_mat4(*bake_transform, pt));
                    }
                } else {
                    dst_mesh.positions.insert(
                        dst_mesh.positions.end(),
                        cc_out.positions.begin(),
                        cc_out.positions.end());
                }

                // If authored normals exist and subdivision didn't alter topology
                // (eff_subdiv_level == 0 && !mesh_has_disp), honor authored normals?
                // Wait: here use_catmull_clark at level 0 only runs when
                // !has_authored_normals OR mesh_has_disp.
                const bool use_cc_normals = !cc_out.corner_normals.empty();
                if (use_cc_normals) {
                    dst_mesh.normals.domain = MeshAttributeDomain::corner;
                }
                const bool has_out_uvs = !cc_out.corner_uvs.empty();
                if (has_out_uvs) {
                    dst_mesh.uv.domain = MeshAttributeDomain::corner;
                    dst_mesh.default_uv_available = true;
                }

                std::size_t corner_cursor = 0u;
                const std::size_t out_npts = cc_out.positions.size();
                for (std::size_t f = 0u; f < cc_out.face_vertex_counts.size(); ++f) {
                    const std::size_t vc = cc_out.face_vertex_counts[f];
                    if (vc < 3u || corner_cursor + vc > cc_out.face_vertex_indices.size()) {
                        corner_cursor += vc;
                        continue;
                    }
                    const std::uint32_t base_ptex_id = cc_out.face_ptex_ids[f];
                    const auto [u0, v0_uv, u1, v1_uv] = cc_out.corner_parameters.empty()
                        ? cc_out.face_ptex_uv_bounds[f] : std::array<float, 4>{};
                    const std::array<Vec2f, 4u> quad_ptex_uvs{{
                        {u0, v0_uv}, {u1, v0_uv}, {u1, v1_uv}, {u0, v1_uv}}};
                    const std::uint8_t is_smooth =
                        (f < cc_out.face_smooth.size()) ? cc_out.face_smooth[f] : 0u;
                    const std::uint32_t i0 = cc_out.face_vertex_indices[corner_cursor];
                    for (std::size_t k = 1u; k + 1u < vc; ++k) {
                        const std::size_t c1 =
                            corner_cursor + (flip_winding ? (k + 1u) : k);
                        const std::size_t c2 =
                            corner_cursor + (flip_winding ? k : (k + 1u));
                        const std::uint32_t i1 = cc_out.face_vertex_indices[c1];
                        const std::uint32_t i2 = cc_out.face_vertex_indices[c2];
                        if (i0 >= out_npts || i1 >= out_npts || i2 >= out_npts) {
                            continue;
                        }
                        dst_mesh.triangles.push_back({
                            base_vertex + i0, base_vertex + i1, base_vertex + i2});
                        dst_mesh.triangle_material_slots.push_back(
                            face_slots.empty() ? 0u : face_slots[cc_out.face_source_indices[f]]);
                        if (display_out) {
                            const auto face = cc_out.face_source_indices[f];
                            const auto absent = std::numeric_limits<std::size_t>::max();
                            display_out->values.insert(display_out->values.end(), 3u,
                                                           display->get(face, absent, absent));
                        }
                        dst_mesh.triangle_smooth.push_back(
                            use_cc_normals ? is_smooth : 0u);
                        const std::uint32_t sub_tri =
                            (vc == 4u && k == 2u) ? 1u : 0u;
                        if (!cc_out.corner_parameters.empty()) {
                            push_ptex_tri_data(base_ptex_id, sub_tri, cc_out.corner_parameters[corner_cursor],
                                               cc_out.corner_parameters[c1], cc_out.corner_parameters[c2]);
                        } else if (vc == 4u) {
                            const std::size_t q1 = flip_winding ? (k + 1u) : k;
                            const std::size_t q2 = flip_winding ? k : (k + 1u);
                            push_ptex_tri_data(
                                base_ptex_id, sub_tri,
                                quad_ptex_uvs[0u], quad_ptex_uvs[q1], quad_ptex_uvs[q2]);
                        } else {
                            push_ptex_tri_data(
                                base_ptex_id, sub_tri,
                                {0.0f, 0.0f}, {1.0f, 0.0f}, {0.5f, 1.0f});
                        }
                        if (use_cc_normals) {
                            Vec3f n0 = cc_out.corner_normals[corner_cursor];
                            Vec3f n1 = cc_out.corner_normals[c1];
                            Vec3f n2 = cc_out.corner_normals[c2];
                            if (nmat) {
                                n0 = transform_normal_3x3(*nmat, n0);
                                n1 = transform_normal_3x3(*nmat, n1);
                                n2 = transform_normal_3x3(*nmat, n2);
                            }
                            dst_mesh.normals.values.push_back(n0);
                            dst_mesh.normals.values.push_back(n1);
                            dst_mesh.normals.values.push_back(n2);
                        }
                        emit_charts(cc_out.additional_uvs, corner_cursor, c1, c2);
                        if (has_out_uvs) {
                            dst_mesh.uv.values.push_back(cc_out.corner_uvs[corner_cursor]);
                            dst_mesh.uv.values.push_back(cc_out.corner_uvs[c1]);
                            dst_mesh.uv.values.push_back(cc_out.corner_uvs[c2]);
                        }
                    }
                    corner_cursor += vc;
                }
                if (has_out_uvs && bake_transform == nullptr && base_vertex == 0u) {
                    dst_mesh.uv_layers["st"] = dst_mesh.uv;
                }
                return !dst_mesh.triangles.empty();
            }
        }

        // Direct cage path (`subdivisionScheme == "none"`, authored normals at level 0,
        // `flat_cage`, or O(F) fast smooth vertex normals for large/uncreased level-0 Catmull-Clark).
        std::vector<Vec3f> fast_smooth_normals;
        const bool use_fast_smooth_normals =
            is_catmull_clark && !options.flat_cage && !has_authored_normals;
        if (use_fast_smooth_normals) {
            fast_smooth_normals.assign(points.size(), Vec3f{0.0f, 0.0f, 0.0f});
            // Match Hydra's smooth cage normals at shared vertices. A
            // non-planar polygon can contribute a different normal at each
            // corner. Keep the corner area until the final normalization.
            const auto *positions = points.cdata();
            const auto *corners = indices.cdata();
            std::size_t offset = 0u;
            for (const int count : counts) {
                const auto size = static_cast<std::size_t>(std::max(count, 0));
                if (size > indices.size() - offset) break;
                const auto *face = corners + offset;
                offset += size;
                if (size < 3u || !std::all_of(face, face + size, [&](int i) {
                        return i >= 0 && static_cast<std::size_t>(i) < points.size();
                    })) {
                    continue;
                }
                for (std::size_t i = 0u; i < size; ++i) {
                    const auto &origin = positions[face[i]];
                    const auto &before = positions[face[i == 0u ? size - 1u : i - 1u]];
                    const auto &after = positions[face[i + 1u == size ? 0u : i + 1u]];
                    const auto contribution = pxr::GfCross(after - origin, before - origin);
                    const auto n = is_left_handed ? -contribution : contribution;
                    auto &sum = fast_smooth_normals[static_cast<std::size_t>(face[i])];
                    sum.x += n[0];
                    sum.y += n[1];
                    sum.z += n[2];
                }
            }
            for (auto &n : fast_smooth_normals) {
                n = norm3(n);
            }
        }

        const std::uint32_t base_vertex =
            static_cast<std::uint32_t>(dst_mesh.positions.size());
        dst_mesh.positions.reserve(base_vertex + points.size());
        if (bake_transform != nullptr) {
            for (const auto &pt : points) {
                dst_mesh.positions.push_back(transform_point_mat4(
                    *bake_transform, Vec3f{pt[0], pt[1], pt[2]}));
            }
        } else {
            for (const auto &pt : points) {
                dst_mesh.positions.push_back(Vec3f{pt[0], pt[1], pt[2]});
            }
        }

        if (has_authored_normals || use_fast_smooth_normals) {
            dst_mesh.normals.domain = MeshAttributeDomain::corner;
        }
        if (uvs_point && bake_transform == nullptr && base_vertex == 0u) {
            dst_mesh.uv.domain = MeshAttributeDomain::point;
            dst_mesh.uv.values.reserve(points.size());
            for (const auto &uv : src_uvs) {
                dst_mesh.uv.values.push_back(Vec2f{uv[0], uv[1]});
            }
            dst_mesh.default_uv_available = true;
            dst_mesh.uv_layers["st"] = dst_mesh.uv;
        } else if (uvs_corner || uvs_point) {
            dst_mesh.uv.domain = MeshAttributeDomain::corner;
            dst_mesh.default_uv_available = true;
        }

        const auto fetch_corner_normal = [&](std::size_t face_idx,
                                             std::size_t corner,
                                             int vert_idx) -> Vec3f {
            Vec3f n{0.0f, 0.0f, 1.0f};
            if (use_fast_smooth_normals) {
                n = fast_smooth_normals[static_cast<std::size_t>(vert_idx)];
            } else if (normals_corner) {
                const auto &sn = src_normals[corner];
                n = {sn[0], sn[1], sn[2]};
            } else if (normals_point) {
                const auto &sn = src_normals[static_cast<std::size_t>(vert_idx)];
                n = {sn[0], sn[1], sn[2]};
            } else if (normals_uniform) {
                const auto &sn = src_normals[face_idx];
                n = {sn[0], sn[1], sn[2]};
            } else if (normals_constant) {
                const auto &sn = src_normals[0u];
                n = {sn[0], sn[1], sn[2]};
            }
            return nmat ? transform_normal_3x3(*nmat, n) : norm3(n);
        };
        const auto fetch_corner_uv = [&](std::size_t corner,
                                         int vert_idx) -> Vec2f {
            if (uvs_corner) {
                const std::size_t uv_idx =
                    !st_indices.empty()
                        ? static_cast<std::size_t>(st_indices[corner])
                        : corner;
                if (uv_idx < src_uvs.size()) {
                    return Vec2f{src_uvs[uv_idx][0], src_uvs[uv_idx][1]};
                }
            } else if (uvs_point) {
                return Vec2f{src_uvs[static_cast<std::size_t>(vert_idx)][0],
                             src_uvs[static_cast<std::size_t>(vert_idx)][1]};
            }
            return {};
        };

        constexpr std::array<Vec2f, 4u> kUnitQuadPtexUVs{{
            {0.0f, 0.0f}, {1.0f, 0.0f}, {1.0f, 1.0f}, {0.0f, 1.0f}}};

        std::size_t corner_cursor = 0u;
        const std::size_t num_pts = points.size();
        for (std::size_t f = 0u; f < counts.size(); ++f) {
            const std::size_t vc = static_cast<std::size_t>(
                std::max(counts[f], 0));
            if (corner_cursor + vc > indices.size()) {
                break;
            }
            if (vc >= 3u) {
                const std::uint32_t base_ptex_id = face_ptex_ids[f];
                const int i0 = indices[corner_cursor];
                for (std::size_t k = 1u; k + 1u < vc; ++k) {
                    const std::size_t c1 =
                        corner_cursor + (flip_winding ? (k + 1u) : k);
                    const std::size_t c2 =
                        corner_cursor + (flip_winding ? k : (k + 1u));
                    const int i1 = indices[c1];
                    const int i2 = indices[c2];
                    if (i0 < 0 || i1 < 0 || i2 < 0 ||
                        static_cast<std::size_t>(i0) >= num_pts ||
                        static_cast<std::size_t>(i1) >= num_pts ||
                        static_cast<std::size_t>(i2) >= num_pts) {
                        continue;
                    }
                    const std::uint32_t vi0 = base_vertex + static_cast<std::uint32_t>(i0);
                    const std::uint32_t vi1 = base_vertex + static_cast<std::uint32_t>(i1);
                    const std::uint32_t vi2 = base_vertex + static_cast<std::uint32_t>(i2);
                    dst_mesh.triangles.push_back({vi0, vi1, vi2});
                    dst_mesh.triangle_material_slots.push_back(face_slots.empty() ? 0u : face_slots[f]);
                    if (display_out) {
                        auto &colors = display_out->values;
                        colors.push_back(display->get(f, i0, corner_cursor));
                        colors.push_back(display->get(f, i1, c1));
                        colors.push_back(display->get(f, i2, c2));
                    }

                    const std::uint32_t sub_tri =
                        (vc == 4u && k == 2u) ? 1u : 0u;
                    if (vc == 4u) {
                        const std::size_t q1 = flip_winding ? (k + 1u) : k;
                        const std::size_t q2 = flip_winding ? k : (k + 1u);
                        push_ptex_tri_data(
                            base_ptex_id, sub_tri,
                            kUnitQuadPtexUVs[0u], kUnitQuadPtexUVs[q1], kUnitQuadPtexUVs[q2]);
                    } else {
                        push_ptex_tri_data(
                            base_ptex_id, sub_tri,
                            {0.0f, 0.0f}, {1.0f, 0.0f}, {0.5f, 1.0f});
                    }

                    std::uint8_t is_smooth = 0u;
                    if (has_authored_normals || use_fast_smooth_normals) {
                        const Vec3f n0 = fetch_corner_normal(f, corner_cursor, i0);
                        const Vec3f n1 = fetch_corner_normal(f, c1, i1);
                        const Vec3f n2 = fetch_corner_normal(f, c2, i2);
                        dst_mesh.normals.values.push_back(n0);
                        dst_mesh.normals.values.push_back(n1);
                        dst_mesh.normals.values.push_back(n2);
                        if (normals_point || use_fast_smooth_normals) {
                            is_smooth = 1u;
                        } else {
                            const Vec3f p0 = dst_mesh.positions[vi0];
                            const Vec3f p1 = dst_mesh.positions[vi1];
                            const Vec3f p2 = dst_mesh.positions[vi2];
                            const Vec3f e1{p1.x - p0.x, p1.y - p0.y, p1.z - p0.z};
                            const Vec3f e2{p2.x - p0.x, p2.y - p0.y, p2.z - p0.z};
                            const Vec3f ng = norm3({
                                e1.y * e2.z - e1.z * e2.y,
                                e1.z * e2.x - e1.x * e2.z,
                                e1.x * e2.y - e1.y * e2.x});
                            auto dot_n = [](Vec3f a, Vec3f b) noexcept {
                                return a.x * b.x + a.y * b.y + a.z * b.z;
                            };
                            const bool flat_face =
                                dot_n(n0, ng) >= 0.9999f &&
                                dot_n(n1, ng) >= 0.9999f &&
                                dot_n(n2, ng) >= 0.9999f &&
                                dot_n(n0, n1) >= 0.9999f &&
                                dot_n(n0, n2) >= 0.9999f;
                            is_smooth = flat_face ? 0u : 1u;
                        }
                    }
                    dst_mesh.triangle_smooth.push_back(is_smooth);

                    emit_charts(charts, corner_cursor, c1, c2);
                    if (dst_mesh.uv.domain == MeshAttributeDomain::corner &&
                        !src_uvs.empty()) {
                        dst_mesh.uv.values.push_back(
                            fetch_corner_uv(corner_cursor, i0));
                        dst_mesh.uv.values.push_back(
                            fetch_corner_uv(c1, i1));
                        dst_mesh.uv.values.push_back(
                            fetch_corner_uv(c2, i2));
                    }
                }
            }
            corner_cursor += vc;
        }
        if (!dst_mesh.uv.values.empty() && bake_transform == nullptr &&
            base_vertex == 0u && !dst_mesh.uv_layers.contains("st")) {
            dst_mesh.uv_layers["st"] = dst_mesh.uv;
        }
        return !dst_mesh.triangles.empty();
    };

    constexpr std::size_t kMaxSingleMeshTris = 2'000'000u;
    auto split_oversized_mesh = [](contract::TriangleMeshDesc &&src,
                                   std::vector<contract::TriangleMeshDesc> &out_parts) {
        const std::size_t total_tris = src.triangles.size();
        if (total_tris == 0u) {
            return;
        }
        if (total_tris <= kMaxSingleMeshTris) {
            out_parts.push_back(std::move(src));
            return;
        }
        const std::size_t n_pts = src.positions.size();
        const bool has_mat_slots =
            src.triangle_material_slots.size() == total_tris;
        const bool has_smooth =
            src.triangle_smooth.size() == total_tris;
        const bool has_ptex_data =
            src.triangle_ptex_face_data.size() == total_tris;
        const bool has_ptex_id =
            src.triangle_ptex_face_id.size() == total_tris;
        const bool normals_corner =
            src.normals.values.size() == total_tris * 3u;
        const bool normals_point =
            !normals_corner && src.normals.values.size() == n_pts;
        const bool uvs_corner =
            src.uv.values.size() == total_tris * 3u;
        const bool uvs_point =
            !uvs_corner && src.uv.values.size() == n_pts;
        const bool ptex_uv_corner =
            src.ptex_uv.values.size() == total_tris * 3u;
        const bool ptex_uv_point =
            !ptex_uv_corner && src.ptex_uv.values.size() == n_pts;
        const bool copy_st_layer = src.uv_layers.contains("st");

        constexpr std::uint32_t kInvalidVertex = ~std::uint32_t{0u};
        std::vector<std::uint32_t> vmap(n_pts, kInvalidVertex);
        std::vector<std::uint32_t> rev_verts;
        std::size_t part_idx = 0u;
        for (std::size_t t0 = 0u; t0 < total_tris;
             t0 += kMaxSingleMeshTris, ++part_idx) {
            const std::size_t t1 =
                std::min(t0 + kMaxSingleMeshTris, total_tris);
            const std::size_t c_tris = t1 - t0;

            contract::TriangleMeshDesc chunk;
            chunk.name = src.name + "_part" + std::to_string(part_idx);
            chunk.material_slots = src.material_slots;
            chunk.default_uv_available = src.default_uv_available;
            chunk.normals.domain = src.normals.domain;
            chunk.uv.domain = src.uv.domain;
            chunk.ptex_uv.domain = src.ptex_uv.domain;
            for (const auto &[name, attr] : src.uv_layers) {
                if (name == "st") continue;
                auto &dst = chunk.uv_layers[name];
                dst.domain = MeshAttributeDomain::corner;
                dst.values.assign(attr.values.begin() + static_cast<std::ptrdiff_t>(t0 * 3u),
                                  attr.values.begin() + static_cast<std::ptrdiff_t>(t1 * 3u));
            }
            if (const auto it = src.color_attributes.find(display_layer); it != src.color_attributes.end()) {
                auto &dst = chunk.color_attributes[display_layer];
                dst.domain = MeshAttributeDomain::corner;
                dst.values.assign(it->second.values.begin() + static_cast<std::ptrdiff_t>(t0 * 3u),
                                  it->second.values.begin() + static_cast<std::ptrdiff_t>(t1 * 3u));
            }
            chunk.triangles.reserve(c_tris);
            chunk.positions.reserve(std::min(n_pts, c_tris * 2u));
            rev_verts.clear();

            for (std::size_t t = t0; t < t1; ++t) {
                const auto &tri = src.triangles[t];
                std::array<std::uint32_t, 3u> remapped{};
                for (std::size_t c = 0u; c < 3u; ++c) {
                    const std::uint32_t ov = tri[c];
                    std::uint32_t nv = vmap[ov];
                    if (nv == kInvalidVertex) {
                        nv = static_cast<std::uint32_t>(chunk.positions.size());
                        vmap[ov] = nv;
                        chunk.positions.push_back(src.positions[ov]);
                        rev_verts.push_back(ov);
                    }
                    remapped[c] = nv;
                }
                chunk.triangles.push_back(remapped);
            }
            if (has_mat_slots) {
                chunk.triangle_material_slots.assign(
                    src.triangle_material_slots.begin() +
                        static_cast<std::ptrdiff_t>(t0),
                    src.triangle_material_slots.begin() +
                        static_cast<std::ptrdiff_t>(t1));
            }
            if (has_smooth) {
                chunk.triangle_smooth.assign(
                    src.triangle_smooth.begin() +
                        static_cast<std::ptrdiff_t>(t0),
                    src.triangle_smooth.begin() +
                        static_cast<std::ptrdiff_t>(t1));
            }
            if (has_ptex_data) {
                chunk.triangle_ptex_face_data.assign(
                    src.triangle_ptex_face_data.begin() +
                        static_cast<std::ptrdiff_t>(t0),
                    src.triangle_ptex_face_data.begin() +
                        static_cast<std::ptrdiff_t>(t1));
            }
            if (has_ptex_id) {
                chunk.triangle_ptex_face_id.assign(
                    src.triangle_ptex_face_id.begin() +
                        static_cast<std::ptrdiff_t>(t0),
                    src.triangle_ptex_face_id.begin() +
                        static_cast<std::ptrdiff_t>(t1));
            }
            if (normals_corner) {
                chunk.normals.values.assign(
                    src.normals.values.begin() +
                        static_cast<std::ptrdiff_t>(t0 * 3u),
                    src.normals.values.begin() +
                        static_cast<std::ptrdiff_t>(t1 * 3u));
            } else if (normals_point) {
                chunk.normals.values.reserve(rev_verts.size());
                for (const auto ov : rev_verts) {
                    chunk.normals.values.push_back(src.normals.values[ov]);
                }
            }
            if (uvs_corner) {
                chunk.uv.values.assign(
                    src.uv.values.begin() +
                        static_cast<std::ptrdiff_t>(t0 * 3u),
                    src.uv.values.begin() +
                        static_cast<std::ptrdiff_t>(t1 * 3u));
            } else if (uvs_point) {
                chunk.uv.values.reserve(rev_verts.size());
                for (const auto ov : rev_verts) {
                    chunk.uv.values.push_back(src.uv.values[ov]);
                }
            }
            if (ptex_uv_corner) {
                chunk.ptex_uv.values.assign(
                    src.ptex_uv.values.begin() +
                        static_cast<std::ptrdiff_t>(t0 * 3u),
                    src.ptex_uv.values.begin() +
                        static_cast<std::ptrdiff_t>(t1 * 3u));
            } else if (ptex_uv_point) {
                chunk.ptex_uv.values.reserve(rev_verts.size());
                for (const auto ov : rev_verts) {
                    chunk.ptex_uv.values.push_back(src.ptex_uv.values[ov]);
                }
            }
            if (copy_st_layer && !chunk.uv.values.empty()) {
                chunk.uv_layers["st"] = chunk.uv;
            }
            for (const auto ov : rev_verts) {
                vmap[ov] = kInvalidVertex;
            }
            out_parts.push_back(std::move(chunk));
        }
        src = {};
    };

    auto append_single_mesh = [&](contract::TriangleMeshDesc &&local_mesh,
                                  contract::MaterialId fallback_mat,
                                  const std::string &prim_path,
                                  std::uint32_t vis_mask,
                                  bool is_caustics_caster,
                                  bool is_caustics_receiver) {
        const std::uint64_t ntris = local_mesh.triangles.size();
        if (ntris == 0u) {
            return;
        }
        Vec3f centroid{0.0f, 0.0f, 0.0f};
        if (!local_mesh.positions.empty()) {
            double sx = 0.0, sy = 0.0, sz = 0.0;
            for (const auto &v : local_mesh.positions) {
                sx += v.x;
                sy += v.y;
                sz += v.z;
            }
            const double inv_n =
                1.0 / static_cast<double>(local_mesh.positions.size());
            centroid = {static_cast<float>(sx * inv_n),
                        static_cast<float>(sy * inv_n),
                        static_cast<float>(sz * inv_n)};
        }
        constexpr float kCellMeters = 32.0f;
        const MergeBucketKey key{
            .light_group = light_links.group(prim_path),
            .cx = static_cast<std::int32_t>(std::floor(centroid.x / kCellMeters)),
            .cy = static_cast<std::int32_t>(std::floor(centroid.y / kCellMeters)),
            .cz = static_cast<std::int32_t>(std::floor(centroid.z / kCellMeters)),
            .visibility_mask = vis_mask,
            .is_caustics_caster = is_caustics_caster,
            .is_caustics_receiver = is_caustics_receiver,
            .has_normals = !local_mesh.normals.values.empty(),
            .has_uvs = !local_mesh.uv.values.empty(),
            .has_ptex_face_id = !local_mesh.triangle_ptex_face_id.empty(),
            .has_ptex_uv = !local_mesh.ptex_uv.values.empty()};

        auto &vec = merge_buckets[key];
        const std::size_t max_tris =
            std::max<std::size_t>(options.static_merge_max_tris, 1u);
        if (vec.empty() ||
            (vec.back().mesh.triangles.size() + ntris > max_tris &&
             vec.back().mesh.triangles.size() > 0u)) {
            vec.emplace_back();
            vec.back().name =
                "StaticCell_" + std::to_string(key.cx) + "_" +
                std::to_string(key.cy) + "_" + std::to_string(key.cz) +
                "_" + std::to_string(vec.size() - 1u);
            vec.back().first_prim_path = prim_path;
            vec.back().mesh.name = vec.back().name;
            vec.back().visibility_mask = vis_mask;
            vec.back().is_caustics_caster = is_caustics_caster;
            vec.back().is_caustics_receiver = is_caustics_receiver;
            vec.back().has_normals = key.has_normals;
            vec.back().has_uvs = key.has_uvs;
            vec.back().has_ptex_face_id = key.has_ptex_face_id;
            vec.back().has_ptex_uv = key.has_ptex_uv;
            if (key.has_normals) {
                vec.back().mesh.normals.domain = MeshAttributeDomain::corner;
            }
            if (key.has_uvs) {
                vec.back().mesh.uv.domain = MeshAttributeDomain::corner;
                vec.back().mesh.default_uv_available = true;
            }
            if (key.has_ptex_uv) {
                vec.back().mesh.ptex_uv.domain = MeshAttributeDomain::corner;
            }
        }

        auto &b = vec.back();
        ++b.prim_count;
        const std::uint32_t v_off =
            static_cast<std::uint32_t>(b.mesh.positions.size());
        b.mesh.positions.insert(
            b.mesh.positions.end(),
            local_mesh.positions.begin(),
            local_mesh.positions.end());

        std::vector<std::uint32_t> slot_remap;
        if (local_mesh.material_slots.empty()) {
            std::uint32_t mapped_slot = 0u;
            if (const auto sit = b.slot_lookup.find(fallback_mat);
                sit != b.slot_lookup.end()) {
                mapped_slot = sit->second;
            } else {
                mapped_slot = static_cast<std::uint32_t>(b.mesh.material_slots.size());
                b.mesh.material_slots.push_back(fallback_mat);
                b.slot_lookup.emplace(fallback_mat, mapped_slot);
            }
            slot_remap.push_back(mapped_slot);
        } else {
            slot_remap.reserve(local_mesh.material_slots.size());
            for (const contract::MaterialId src_mat : local_mesh.material_slots) {
                std::uint32_t mapped_slot = 0u;
                if (const auto sit = b.slot_lookup.find(src_mat);
                    sit != b.slot_lookup.end()) {
                    mapped_slot = sit->second;
                } else {
                    mapped_slot = static_cast<std::uint32_t>(b.mesh.material_slots.size());
                    b.mesh.material_slots.push_back(src_mat);
                    b.slot_lookup.emplace(src_mat, mapped_slot);
                }
                slot_remap.push_back(mapped_slot);
            }
        }

        append_corner_layers(b.mesh, local_mesh);
        profile.reserve_merge(b.mesh.triangles, ntris);
        for (const auto &tri : local_mesh.triangles) {
            b.mesh.triangles.push_back({v_off + tri[0], v_off + tri[1], v_off + tri[2]});
        }
        profile.reserve_merge(b.mesh.triangle_material_slots, ntris);
        for (std::uint64_t ti = 0u; ti < ntris; ++ti) {
            const std::uint32_t src_slot =
                ti < local_mesh.triangle_material_slots.size()
                    ? local_mesh.triangle_material_slots[ti]
                    : 0u;
            const std::uint32_t dst_slot =
                src_slot < slot_remap.size() ? slot_remap[src_slot] : slot_remap[0];
            b.mesh.triangle_material_slots.push_back(dst_slot);
        }
        b.mesh.triangle_smooth.insert(
            b.mesh.triangle_smooth.end(),
            local_mesh.triangle_smooth.begin(),
            local_mesh.triangle_smooth.end());
        b.mesh.triangle_ptex_face_data.insert(
            b.mesh.triangle_ptex_face_data.end(),
            local_mesh.triangle_ptex_face_data.begin(),
            local_mesh.triangle_ptex_face_data.end());
        if (key.has_ptex_face_id) {
            b.mesh.triangle_ptex_face_id.insert(
                b.mesh.triangle_ptex_face_id.end(),
                local_mesh.triangle_ptex_face_id.begin(),
                local_mesh.triangle_ptex_face_id.end());
        }
        if (key.has_ptex_uv) {
            b.mesh.ptex_uv.values.insert(
                b.mesh.ptex_uv.values.end(),
                local_mesh.ptex_uv.values.begin(),
                local_mesh.ptex_uv.values.end());
        }
        if (key.has_normals) {
            b.mesh.normals.values.insert(
                b.mesh.normals.values.end(),
                local_mesh.normals.values.begin(),
                local_mesh.normals.values.end());
        }
        if (key.has_uvs) {
            b.mesh.uv.values.insert(
                b.mesh.uv.values.end(),
                local_mesh.uv.values.begin(),
                local_mesh.uv.values.end());
        }
    };

    auto append_to_merge_buckets = [&](contract::TriangleMeshDesc &&local_mesh,
                                       contract::MaterialId fallback_mat,
                                       const std::string &prim_path,
                                       std::uint32_t vis_mask = contract::all_ray_visibility,
                                       bool is_caustics_caster = false,
                                       bool is_caustics_receiver = false) {
        if (local_mesh.triangles.empty()) {
            return;
        }
        std::vector<contract::TriangleMeshDesc> parts;
        split_oversized_mesh(std::move(local_mesh), parts);
        for (auto &part : parts) {
            append_single_mesh(
                std::move(part), fallback_mat, prim_path,
                vis_mask, is_caustics_caster, is_caustics_receiver);
        }
    };

    std::string partition_page_summary;
    std::string partition_record_summary;
    ReconcileChecksum128 reconcile_non_pi_meshes_hash;
    ReconcileChecksum128 reconcile_non_pi_curves_hash;
    ReconcileChecksum128 reconcile_volumes_hash;
    ReconcileChecksum128 global_pi_depth0_hash;
    ReconcileChecksum128 global_pi_nested_hash;
    std::uint64_t total_pi_draw_items = 0ull;
    std::string reconcile_id_scratch;

    pxr::UsdGeomXformCache xform_cache{sample.time()};
    std::vector<DomeLightRecord> domes;
    std::optional<contract::CameraId> first_camera;
    std::optional<contract::CameraId> preferred_camera;

    const auto append_prototype = [&](ProtoGroup &pg, const pxr::UsdPrim &prim,
                                      const pxr::UsdPrim &proto, const std::string &sub_key,
                                      const contract::TriangleMeshDesc &local_mesh) {
        const std::uint64_t ntris = local_mesh.triangles.size();
        ++out.stats.logical_meshes;
        out.stats.logical_triangles += ntris;
        reconcile_non_pi_meshes_hash.add("mesh", prim.GetPath().GetString());

        const bool has_normals = !local_mesh.normals.values.empty();
        const bool has_uvs = !local_mesh.uv.values.empty();
        const bool has_ptex_face_id = !local_mesh.triangle_ptex_face_id.empty();
        const bool has_ptex_uv = !local_mesh.ptex_uv.values.empty();
        const std::size_t max_tris = std::max<std::size_t>(
            options.static_merge_max_tris, 1u);

        std::size_t bucket_idx = pg.buckets.size();
        for (std::size_t bi = 0u; bi < pg.buckets.size(); ++bi) {
            const auto &cand = pg.buckets[bi];
            if (cand.has_normals == has_normals &&
                cand.has_uvs == has_uvs &&
                cand.has_ptex_face_id == has_ptex_face_id &&
                cand.has_ptex_uv == has_ptex_uv &&
                (cand.mesh.triangles.empty() ||
                 cand.mesh.triangles.size() + ntris <= max_tris)) {
                bucket_idx = bi;
                break;
            }
        }
        if (bucket_idx == pg.buckets.size()) {
            pg.buckets.emplace_back();
            auto &nb = pg.buckets.back();
            nb.has_normals = has_normals;
            nb.has_uvs = has_uvs;
            nb.has_ptex_face_id = has_ptex_face_id;
            nb.has_ptex_uv = has_ptex_uv;
            nb.mesh.name = proto.GetName().GetString() +
                           "_b" + std::to_string(bucket_idx);
            if (has_normals) {
                nb.mesh.normals.domain = MeshAttributeDomain::corner;
            }
            if (has_uvs) {
                nb.mesh.uv.domain = MeshAttributeDomain::corner;
                nb.mesh.default_uv_available = true;
            }
            if (has_ptex_uv) {
                nb.mesh.ptex_uv.domain = MeshAttributeDomain::corner;
            }
        }

        auto &b = pg.buckets[bucket_idx];
        const std::uint32_t slot_idx =
            static_cast<std::uint32_t>(b.default_material_slots.size());
        b.default_material_slots.insert(b.default_material_slots.end(),
                                        local_mesh.material_slots.begin(),
                                        local_mesh.material_slots.end());

        const std::uint32_t v_off =
            static_cast<std::uint32_t>(b.mesh.positions.size());
        b.mesh.positions.insert(
            b.mesh.positions.end(),
            local_mesh.positions.begin(),
            local_mesh.positions.end());
        append_corner_layers(b.mesh, local_mesh);
        profile.reserve_merge(b.mesh.triangles, ntris);
        for (const auto &tri : local_mesh.triangles) {
            b.mesh.triangles.push_back(
                {v_off + tri[0], v_off + tri[1], v_off + tri[2]});
        }
        profile.reserve_merge(b.mesh.triangle_material_slots, ntris);
        if (local_mesh.material_slots.size() == 1u) {
            auto &slots = b.mesh.triangle_material_slots;
            slots.insert(slots.end(), ntris, slot_idx);
        } else {
            for (const auto slot : local_mesh.triangle_material_slots) {
                b.mesh.triangle_material_slots.push_back(slot_idx + slot);
            }
        }
        b.mesh.triangle_smooth.insert(
            b.mesh.triangle_smooth.end(),
            local_mesh.triangle_smooth.begin(),
            local_mesh.triangle_smooth.end());
        b.mesh.triangle_ptex_face_data.insert(
            b.mesh.triangle_ptex_face_data.end(),
            local_mesh.triangle_ptex_face_data.begin(),
            local_mesh.triangle_ptex_face_data.end());
        if (has_ptex_face_id) {
            b.mesh.triangle_ptex_face_id.insert(
                b.mesh.triangle_ptex_face_id.end(),
                local_mesh.triangle_ptex_face_id.begin(),
                local_mesh.triangle_ptex_face_id.end());
        }
        if (has_ptex_uv) {
            b.mesh.ptex_uv.values.insert(
                b.mesh.ptex_uv.values.end(),
                local_mesh.ptex_uv.values.begin(),
                local_mesh.ptex_uv.values.end());
        }
        if (has_normals) {
            b.mesh.normals.values.insert(
                b.mesh.normals.values.end(),
                local_mesh.normals.values.begin(),
                local_mesh.normals.values.end());
        }
        if (has_uvs) {
            b.mesh.uv.values.insert(
                b.mesh.uv.values.end(),
                local_mesh.uv.values.begin(),
                local_mesh.uv.values.end());
        }
        pg.sub_mesh_slots.emplace(
            sub_key,
            ProtoSubSlot{
                .bucket_idx = bucket_idx,
                .slot_idx = slot_idx,
                .slot_count = static_cast<std::uint32_t>(local_mesh.material_slots.size()),
                .tri_count = ntris});
    };

    const auto append_static = [&](const pxr::UsdPrim &prim, contract::MaterialId material,
                                   std::uint32_t visibility, bool caster, bool receiver,
                                   contract::TriangleMeshDesc &&mesh) {
        ++out.stats.logical_meshes;
        out.stats.logical_triangles += mesh.triangles.size();
        const auto path = prim.GetPath().GetString();
        reconcile_non_pi_meshes_hash.add("mesh", path);
        append_to_merge_buckets(std::move(mesh), material, path, visibility, caster, receiver);
    };

    // Stage reads are concurrent only within a flush. Resolve materials, mutate
    // transform/binding caches and assign slots on the traversal thread. Ptex,
    // displacement and the legacy global subdivision budget stay serial.
    struct PendingMesh {
        ProtoGroup *group;
        pxr::UsdPrim prim, proto;
        std::string key;
        Mat4f bake, world;
        contract::MaterialId material;
        std::vector<FaceBinding> bindings;
        std::uint32_t visibility;
        bool caster, receiver;
        contract::TriangleMeshDesc mesh{};
        MeshReport report{};
        bool valid{};
    };
    // Limit simultaneous cages, never the tessellation rate or output size.
    constexpr std::size_t max_batch_corners = 256u * 1024u;
    std::size_t pending_corners = 0u;
    std::vector<PendingMesh> pending_meshes;
    if (parallel_meshes) { pending_meshes.reserve(mesh_batch_size); }
    const auto merge_mesh_report = [&](const MeshReport &report) {
        profile.mesh.calls += report.timing.calls;
        profile.mesh.elapsed += report.timing.elapsed;
        const auto &stats = report.subdivision;
        subdivision_stats.meshes += stats.meshes;
        subdivision_stats.faces += stats.faces;
        subdivision_stats.triangles += stats.triangles;
        subdivision_stats.varying_rate_faces += stats.varying_rate_faces;
        subdivision_stats.outside_faces += stats.outside_faces;
        subdivision_stats.max_edge_rate = std::max(subdivision_stats.max_edge_rate, stats.max_edge_rate);
        subdivision_protected += report.protected_meshes;
        subdivision_rejected += report.rejected;
        bad_subset |= report.bad_subset;
        for (const auto &line : report.diagnostics) { out.diagnostics.push_back(line); }
    };
    const auto flush_meshes = [&] {
        if (pending_meshes.empty()) { return; }
        const auto start = UsdLoadProfile::Clock::now();
        const auto convert = [&](PendingMesh &p) {
            p.valid = convert_mesh_data(pxr::UsdGeomMesh{p.prim}, &p.bake, p.world,
                                        p.material, {}, p.bindings, p.mesh, false, &p.report);
        };
        bool retry = false;
        try {
            psycles::parallel_for(pending_meshes.size(), [&](std::size_t i) { convert(pending_meshes[i]); });
        } catch (const std::bad_alloc &) {
            // No result has been published. Release all batch outputs and retry
            // one at a time so transient parallel memory pressure is recoverable.
            for (auto &p : pending_meshes) {
                p.mesh = {};
                p.report = {};
            }
            retry = true;
        }
        for (auto &p : pending_meshes) {
            if (retry) { convert(p); }
            merge_mesh_report(p.report);
            if (p.valid) {
                if (p.group) {
                    append_prototype(*p.group, p.prim, p.proto, p.key, p.mesh);
                } else {
                    append_static(p.prim, p.material, p.visibility, p.caster, p.receiver, std::move(p.mesh));
                }
            }
            p.mesh = {};
        }
        ++profile.mesh_batches;
        profile.batched_meshes += pending_meshes.size();
        profile.mesh_batch_time += UsdLoadProfile::Clock::now() - start;
        pending_meshes.clear();
        pending_corners = 0u;
    };

    struct RawCageKey {
        const DisplayData *display{};
        pxr::VtArray<pxr::GfVec3f> points;
        pxr::VtArray<int> counts;
        pxr::VtArray<int> indices;
        bool is_left_handed{false};
        pxr::TfToken subdiv_scheme;
        pxr::TfToken normals_interp;
        pxr::VtArray<pxr::GfVec3f> src_normals;
        MeshUV uv;
        NamedUVs named;
        bool has_ptex_offsets{false};
        bool has_single_ptex_offset{false};
        int single_ptex_offset{0};
        pxr::VtArray<int> ptex_offsets;
        pxr::VtArray<int> crease_indices, crease_lengths, corner_indices, holes;
        pxr::VtArray<float> crease_sharpnesses, corner_sharpnesses;
        pxr::TfToken interp_boundary, face_varying_linear, triangle_rule;
        SubdivisionPolicy policy{};
        bool has_authored_creases_or_corners{false};
        contract::MaterialId mat_id{};
        std::vector<std::pair<std::uint64_t, pxr::VtIntArray>> subset_bindings;
        pxr::TfToken subset_family;
    };
    struct PreSubdivOccurrence {
        pxr::UsdPrim prim;
        std::string prim_path;
        std::string name;
        contract::InstanceId iid{};
        std::uint32_t visibility_mask{contract::all_ray_visibility};
        std::shared_ptr<const contract::InstanceLightLinks> light_links;
        bool is_caustics_caster{false};
        bool is_caustics_receiver{false};
    };
    struct PreSubdivGroup {
        RawCageKey key;
        pxr::UsdGeomMesh first_mesh;
        contract::GeometryId gid{};
        contract::MaterialId mat_id{};
        PtexDisplacementSpec disp_spec{};
        std::vector<FaceBinding> bindings;
        Mat4f largest_world_core{};
        float max_scale{0.0f};
        std::vector<Mat4f> placements;
        std::vector<PreSubdivOccurrence> occurrences;
    };
    std::vector<PreSubdivGroup> pre_subdiv_groups;
    std::unordered_map<std::uint64_t, std::vector<std::size_t>> pre_subdiv_buckets;
    auto max_axis_scale = [](const Mat4f &m) noexcept -> float {
        auto len = [&](int c) noexcept {
            const float x = m.elements[c * 4 + 0];
            const float y = m.elements[c * 4 + 1];
            const float z = m.elements[c * 4 + 2];
            return std::sqrt(x * x + y * y + z * z);
        };
        return std::max({len(0), len(1), len(2)});
    };
    auto vt_eq = []<typename T>(const pxr::VtArray<T> &a, const pxr::VtArray<T> &b) {
        return a.size() == b.size() &&
               (a.cdata() == b.cdata() || std::equal(a.cbegin(), a.cend(), b.cbegin()));
    };
    auto raw_cage_equal = [&](const RawCageKey &a, const RawCageKey &b) {
        if (a.display != b.display &&
            (!a.display || !b.display || *a.display != *b.display)) return false;
        if (a.mat_id != b.mat_id || a.is_left_handed != b.is_left_handed ||
            a.subdiv_scheme != b.subdiv_scheme || a.normals_interp != b.normals_interp ||
            a.uv.interpolation != b.uv.interpolation || a.has_ptex_offsets != b.has_ptex_offsets ||
            a.has_single_ptex_offset != b.has_single_ptex_offset ||
            a.single_ptex_offset != b.single_ptex_offset ||
            a.interp_boundary != b.interp_boundary ||
            a.face_varying_linear != b.face_varying_linear ||
            a.triangle_rule != b.triangle_rule || a.subset_family != b.subset_family ||
            a.policy.valid != b.policy.valid ||
            a.policy.adaptive_outside != b.policy.adaptive_outside ||
            a.policy.minimum_level != b.policy.minimum_level ||
            a.policy.uniform_level != b.policy.uniform_level ||
            a.has_authored_creases_or_corners != b.has_authored_creases_or_corners ||
            a.subset_bindings.size() != b.subset_bindings.size()) {
            return false;
        }
        if (a.named.size() != b.named.size()) return false;
        for (const auto &[name, x] : a.named) {
            const auto it = b.named.find(name);
            if (it == b.named.end()) return false;
            const auto &y = it->second;
            if (x.interpolation != y.interpolation || !vt_eq(x.values, y.values) ||
                !vt_eq(x.indices, y.indices) ||
                !vt_eq(x.face_varying_indices, y.face_varying_indices)) return false;
        }
        if (!vt_eq(a.points, b.points) || !vt_eq(a.counts, b.counts) ||
            !vt_eq(a.indices, b.indices) || !vt_eq(a.src_normals, b.src_normals) ||
            !vt_eq(a.uv.values, b.uv.values) || !vt_eq(a.uv.indices, b.uv.indices) ||
            !vt_eq(a.uv.face_varying_indices, b.uv.face_varying_indices) ||
            !vt_eq(a.ptex_offsets, b.ptex_offsets) ||
            !vt_eq(a.crease_indices, b.crease_indices) ||
            !vt_eq(a.crease_lengths, b.crease_lengths) ||
            !vt_eq(a.crease_sharpnesses, b.crease_sharpnesses) ||
            !vt_eq(a.corner_indices, b.corner_indices) ||
            !vt_eq(a.corner_sharpnesses, b.corner_sharpnesses) ||
            !vt_eq(a.holes, b.holes)) {
            return false;
        }
        for (std::size_t i = 0u; i < a.subset_bindings.size(); ++i) {
            if (a.subset_bindings[i].first != b.subset_bindings[i].first ||
                !vt_eq(a.subset_bindings[i].second, b.subset_bindings[i].second)) {
                return false;
            }
        }
        return true;
    };
    auto hash_raw_cage = [](const RawCageKey &k) noexcept -> std::uint64_t {
        std::uint64_t h = k.points.size();
        const auto mix = [&](std::uint64_t w) noexcept {
            h = (h ^ w) * 1099511628211ull;
        };
        mix(k.counts.size());
        mix(k.indices.size());
        mix(k.mat_id.value);
        mix(static_cast<std::uint64_t>(k.is_left_handed));
        mix(k.subdiv_scheme.Hash());
        if (k.policy.uniform_level) mix(1u + static_cast<unsigned>(*k.policy.uniform_level));
        mix(k.src_normals.size());
        mix(k.uv.values.size());
        for (const auto &[name, uv] : k.named) {
            mix(std::hash<std::string>{}(name));
            mix(uv.values.size());
        }
        mix(static_cast<std::uint64_t>(k.single_ptex_offset));
        mix(static_cast<std::uint64_t>(k.has_authored_creases_or_corners));
        mix(k.subset_bindings.size());
        if (!k.points.empty()) {
            for (const std::size_t idx : {std::size_t{0}, k.points.size() / 2u, k.points.size() - 1u}) {
                const auto &p = k.points[idx];
                mix(std::bit_cast<std::uint32_t>(p[0]));
                mix(std::bit_cast<std::uint32_t>(p[1]));
                mix(std::bit_cast<std::uint32_t>(p[2]));
            }
        }
        return h;
    };
    auto read_raw_cage = [&](const pxr::UsdGeomMesh &mesh_schema,
                             contract::MaterialId mat_id,
                             const std::vector<FaceBinding> &bindings,
                             RawCageKey &key) -> bool {
        if (!sample.attribute(mesh_schema.GetPointsAttr(), &key.points) ||
            key.points.empty()) {
            return false;
        }
        if (!sample.attribute(mesh_schema.GetFaceVertexCountsAttr(), &key.counts) ||
            !sample.attribute(mesh_schema.GetFaceVertexIndicesAttr(), &key.indices) ||
            key.counts.empty() || key.indices.empty()) {
            return false;
        }
        pxr::TfToken orient = pxr::UsdGeomTokens->rightHanded;
        sample.attribute(mesh_schema.GetOrientationAttr(), &orient);
        key.is_left_handed = (orient == pxr::UsdGeomTokens->leftHanded);
        key.subdiv_scheme = pxr::UsdGeomTokens->catmullClark;
        sample.attribute(mesh_schema.GetSubdivisionSchemeAttr(), &key.subdiv_scheme);
        const pxr::UsdGeomPrimvarsAPI pv_api(mesh_schema);
        auto read_faces = [&](const pxr::UsdGeomPrimvar &pv, bool allow_base) {
            if (!pv || !pv.HasValue()) { return false; }
            if (allow_base && pv.GetTypeName() == pxr::SdfValueTypeNames->Int) {
                key.has_single_ptex_offset = sample.primvar(pv, &key.single_ptex_offset);
                return key.has_single_ptex_offset;
            }
            if (pv.GetTypeName() != pxr::SdfValueTypeNames->IntArray) { return false; }
            const bool read = pv.IsIndexed()
                ? sample.flattened(pv, &key.ptex_offsets)
                : sample.primvar(pv, &key.ptex_offsets);
            if (!read || key.ptex_offsets.empty()) { return false; }
            if (allow_base && key.ptex_offsets.size() == 1u &&
                pv.GetInterpolation() == pxr::UsdGeomTokens->constant) {
                key.single_ptex_offset = key.ptex_offsets.front();
                key.has_single_ptex_offset = true;
                key.ptex_offsets.clear();
            } else {
                key.has_ptex_offsets = true;
            }
            return true;
        };
        static const pxr::TfToken offset_name("ptexFaceOffset");
        static const pxr::TfToken index_name("ptexFaceIndex");
        static const pxr::TfToken glimpse_offset("glimpse:userData:ptexFaceIndexOffset");
        if (!read_faces(pv_api.GetPrimvar(offset_name), true) &&
            !read_faces(pv_api.GetPrimvar(index_name), false)) {
            read_faces(pv_api.FindPrimvarWithInheritance(glimpse_offset), true);
        }
        key.normals_interp = pxr::UsdGeomTokens->faceVarying;
        if (const auto pv_n = pv_api.GetPrimvar(pxr::TfToken("normals"));
            pv_n && pv_n.HasAuthoredValue()) {
            if (sample.flattened(pv_n, &key.src_normals) && !key.src_normals.empty()) {
                key.normals_interp = pv_n.GetInterpolation();
            } else {
                key.src_normals.clear();
            }
        }
        if (key.src_normals.empty() &&
            mesh_schema.GetNormalsAttr().HasAuthoredValue() &&
            sample.attribute(mesh_schema.GetNormalsAttr(), &key.src_normals) &&
            !key.src_normals.empty()) {
            key.normals_interp = mesh_schema.GetNormalsInterpolation();
        }
        key.uv = read_default_mesh_uv(sample, pv_api, options.adaptive_subdivision);
        key.named = named_uvs(pv_api, mat_id, bindings);
        if (key.subdiv_scheme == pxr::UsdGeomTokens->catmullClark) {
            key.interp_boundary = pxr::UsdGeomTokens->edgeAndCorner;
            sample.attribute(mesh_schema.GetInterpolateBoundaryAttr(), &key.interp_boundary);
            sample.attribute(mesh_schema.GetCreaseIndicesAttr(), &key.crease_indices);
            sample.attribute(mesh_schema.GetCreaseLengthsAttr(), &key.crease_lengths);
            sample.attribute(mesh_schema.GetCreaseSharpnessesAttr(), &key.crease_sharpnesses);
            sample.attribute(mesh_schema.GetCornerIndicesAttr(), &key.corner_indices);
            sample.attribute(mesh_schema.GetCornerSharpnessesAttr(), &key.corner_sharpnesses);
            sample.attribute(mesh_schema.GetHoleIndicesAttr(), &key.holes);
            sample.attribute(mesh_schema.GetFaceVaryingLinearInterpolationAttr(),
                             &key.face_varying_linear);
            sample.attribute(mesh_schema.GetTriangleSubdivisionRuleAttr(), &key.triangle_rule);
            key.policy = subdivision_policy(mesh_schema.GetPrim());
            key.has_authored_creases_or_corners =
                mesh_schema.GetCreaseIndicesAttr().HasAuthoredValue() ||
                mesh_schema.GetCornerIndicesAttr().HasAuthoredValue();
        }
        key.display = find_display(mesh_schema.GetPrim());
        key.mat_id = mat_id;
        if (!bindings.empty()) {
            key.subset_family = pxr::UsdShadeMaterialBindingAPI(mesh_schema.GetPrim())
                .GetMaterialBindSubsetsFamilyType();
            key.subset_bindings.reserve(bindings.size());
            for (const auto &binding : bindings) {
                pxr::VtIntArray faces;
                sample.attribute(binding.subset.GetIndicesAttr(), &faces);
                key.subset_bindings.emplace_back(binding.material.value, std::move(faces));
            }
        }
        return true;
    };

    profile.finish("setup");
    auto range = pxr::UsdPrimRange::Stage(
        stage, pxr::UsdTraverseInstanceProxies());
    const auto visible_prim = [&](auto &it) {
        const pxr::UsdPrim prim = *it;
        if (prim.IsPseudoRoot()) {
            return false;
        }
        if (!prim.IsActive()) {
            it.PruneChildren();
            return false;
        }
        if (prim.IsA<pxr::UsdGeomImageable>() && !prim.IsA<pxr::UsdGeomCamera>()) {
            const pxr::UsdGeomImageable img(prim);
            pxr::TfToken vis_tok;
            if (sample.attribute(img.GetVisibilityAttr(), &vis_tok) &&
                vis_tok == pxr::UsdGeomTokens->invisible) {
                it.PruneChildren();
                return false;
            }
        }

        return purposes.accepts(it) && selected_stage_prim(filter_tokens, it);
    };

    // Cache only the visible positions in this same immutable range. Stop
    // before entering any subtree whose pruning belongs to a type handler.
    std::vector<pxr::UsdPrimRange::iterator> pending;
    std::size_t next_prim{};
    const auto reset_material_batch = [&] {
        pending.clear();
        reads.clear();
        next_prim = read_index = 0u;
    };
    const auto next_material_prim = [&](pxr::UsdPrimRange::iterator &it,
                                        const pxr::UsdPrimRange &prims,
                                        const auto &visible) {
        if (next_prim == pending.size()) {
            reset_material_batch();
            for (auto ahead = it; ahead != prims.end() && pending.size() < 4096u; ++ahead) {
                if (!visible(ahead)) { continue; }
                pending.push_back(ahead);
                const auto candidate = *ahead;
                if (candidate.IsA<pxr::UsdGeomPointInstancer>() ||
                    candidate.IsA<pxr::UsdVolVolume>()) { break; }
                if (candidate.IsA<pxr::UsdGeomMesh>()) {
                    reads.emplace_back().prim = candidate;
                }
            }
            if (pending.empty()) { return false; }
            if (!reads.empty()) { prepare_material_reads(); }
        }
        it = pending[next_prim++];
        return true;
    };
    const auto prepared_mesh = [&](const pxr::UsdPrim &prim) -> MaterialRead * {
        return read_index < reads.size() && reads[read_index].prim == prim
                   ? &reads[read_index++] : nullptr;
    };
    std::vector<AnimatedLightEntry> emitted_lights_for_anim;
    for (auto it = range.begin(); it != range.end(); ++it) {
        if (profile.fast_materials && !debug_mat_id) {
            if (!next_material_prim(it, range, visible_prim)) { break; }
        } else if (!visible_prim(it)) {
            continue;
        }
        const pxr::UsdPrim prim = *it;
        if (prim.IsA<pxr::UsdGeomPointInstancer>()) {
            const pxr::UsdGeomPointInstancer pi(prim);
            pxr::VtArray<int> proto_indices;
            sample.attribute(pi.GetProtoIndicesAttr(), &proto_indices);
            if (proto_indices.empty()) {
                pxr::VtArray<pxr::GfVec3f> positions;
                sample.attribute(pi.GetPositionsAttr(), &positions);
                out.stats.logical_point_instances += positions.size();
            } else {
                out.stats.logical_point_instances += proto_indices.size();
            }
            ++out.stats.logical_point_instancers;
            if (!options.include_point_instancers ||
                (!pi_filter_tokens.empty() &&
                 !element_tokens_allow_prim(pi_filter_tokens, prim))) {
                ++out.stats.skipped_point_instancers;
                it.PruneChildren();
                continue;
            }
            std::uint32_t inst_vis_mask = contract::all_ray_visibility;
            bool inst_caster = false;
            bool inst_receiver = false;
            resolve_inst_flags(prim, inst_vis_mask, inst_caster, inst_receiver);
            pending_instancers.push_back(PendingPointInstancer{
                .prim = prim,
                .world_gf = sample.world(xform_cache, prim),
                .visibility_mask = inst_vis_mask,
                .is_caustics_caster = inst_caster,
                .is_caustics_receiver = inst_receiver});
            it.PruneChildren();
            continue;
        }

        if (prim.IsA<pxr::UsdGeomCurves>()) {
            const pxr::UsdGeomCurves curves(prim);
            pxr::VtArray<int> vcounts;
            sample.attribute(curves.GetCurveVertexCountsAttr(), &vcounts);
            out.stats.logical_curves += vcounts.size();
            if (!options.include_curves ||
                (!curve_filter_tokens.empty() &&
                 !element_tokens_allow_prim(curve_filter_tokens, prim))) {
                ++out.stats.skipped_curves;
                continue;
            }
            const auto resolved_mat = resolve_bound_material(prim);
            const contract::MaterialId mat_id = resolved_mat.id;
            const std::string ppath = prim.GetPath().GetString();
            std::string cache_key;
            if (prim.IsInstanceProxy()) {
                const pxr::UsdPrim proto_c = prim.GetPrimInPrototype();
                cache_key = (proto_c ? proto_c.GetPath().GetString() : ppath) +
                            "|m=" + std::to_string(mat_id.value) +
                            "|ri=" + (resolved_mat.is_ri_surface ? "1" : "0");
            } else {
                cache_key = ppath;
            }
            std::vector<contract::GeometryId> chunk_gids;
            if (const auto cit = curve_proto_cache.find(cache_key);
                cit != curve_proto_cache.end()) {
                chunk_gids = cit->second;
            } else {
                build_curve_chunks(curves, vcounts, ppath, cache_key, mat_id,
                                   resolved_mat.is_ri_surface, chunk_gids);
                curve_proto_cache.emplace(cache_key, chunk_gids);
            }

            if (!chunk_gids.empty()) {
                reconcile_non_pi_curves_hash.add("curve", ppath);
                std::uint32_t inst_vis_mask = contract::all_ray_visibility;
                bool inst_caster = false;
                bool inst_receiver = false;
                resolve_inst_flags(prim, inst_vis_mask, inst_caster, inst_receiver);
                const Mat4f world_core = usd_transform_to_core(
                    _space,
                    mat4d_to_core_mat4f(
                        sample.world(xform_cache, prim)));
                for (std::size_t k = 0u; k < chunk_gids.size(); ++k) {
                    contract::InstanceDesc inst;
                    inst.name = (chunk_gids.size() > 1u)
                                    ? (prim.GetName().GetString() + "#c" + std::to_string(k))
                                    : prim.GetName().GetString();
                    inst.geometry = chunk_gids[k];
                    inst.transform = world_core;
                    inst.visibility_mask = inst_vis_mask;
                    inst.light_links = light_links.links(light_links.group(prim.GetPath()));
                    inst.is_caustics_caster = inst_caster;
                    inst.is_caustics_receiver = inst_receiver;
                    const contract::InstanceId iid{_next_id++};
                    delta.emplace<contract::UpsertInstance>(iid, std::move(inst));
                    if (!options.reconcile_json_path.empty()) {
                        reconcile_curve_chunks[ppath].push_back(chunk_gids[k]);
                    }
                    _instance_ids.try_emplace(
                        (chunk_gids.size() > 1u)
                            ? (ppath + "#c" + std::to_string(k))
                            : ppath,
                        iid);
                    ++out.stats.emitted_instances;
                }
            }
            continue;
        }

        if (prim.IsA<pxr::UsdVolVolume>()) {
            ++out.stats.logical_volumes;
            if (!options.include_volumes) {
                ++out.stats.skipped_volumes;
                it.PruneChildren();
                continue;
            }
            const pxr::UsdVolVolume usd_vol(prim);
            const auto resolved_mat = resolve_bound_material(prim);
            const auto volume_timer = profile.measure(profile.volume);
            const contract::MaterialId mat_id = resolved_mat.id;
            const pxr::GfMatrix4d vol_world_gf =
                sample.world(xform_cache, prim);
            const Mat4f local_to_core = usd_transform_to_core(
                _space, mat4d_to_core_mat4f(vol_world_gf));

            std::vector<std::pair<std::string, std::filesystem::path>> vdb_fields;
            std::unordered_set<std::string> seen_field_names;
            auto try_add_field_prim = [&](const pxr::UsdPrim &fp,
                                          std::string fallback_name) {
                if (!fp) {
                    return;
                }
                pxr::SdfAssetPath asset_path;
                bool has_file = false;
                const pxr::UsdVolOpenVDBAsset vdb_schema(fp);
                if (vdb_schema.GetFilePathAttr() &&
                    sample.attribute(vdb_schema.GetFilePathAttr(), &asset_path)) {
                    has_file = true;
                } else if (const auto a1 = fp.GetAttribute(pxr::TfToken("inputs:filePath"));
                           a1 && sample.attribute(a1, &asset_path)) {
                    has_file = true;
                } else if (const auto a2 = fp.GetAttribute(pxr::TfToken("filePath"));
                           a2 && sample.attribute(a2, &asset_path)) {
                    has_file = true;
                }
                if (!has_file) {
                    return;
                }
                std::string fname = std::move(fallback_name);
                pxr::TfToken ftok;
                std::string fstr;
                if (vdb_schema.GetFieldNameAttr()) {
                    if (sample.attribute(vdb_schema.GetFieldNameAttr(), &ftok) &&
                        !ftok.IsEmpty()) {
                        fname = ftok.GetString();
                    } else if (sample.attribute(vdb_schema.GetFieldNameAttr(), &fstr) &&
                               !fstr.empty()) {
                        fname = fstr;
                    }
                }
                if (fname.empty()) {
                    fname = "density";
                }
                std::filesystem::path disk_path =
                    resolve_asset_disk_path(asset_path, stage_dir);
                if (disk_path.empty() || !std::filesystem::exists(disk_path)) {
                    out.diagnostics.push_back(
                        "Missing OpenVDB file for volume " + prim.GetPath().GetString() +
                        ": " + asset_path.GetAssetPath());
                    return;
                }
                if (seen_field_names.emplace(fname).second) {
                    vdb_fields.emplace_back(std::move(fname), std::move(disk_path));
                }
            };

            for (const auto &[rel_name, target_path] : usd_vol.GetFieldPaths()) {
                try_add_field_prim(
                    stage->GetPrimAtPath(target_path), rel_name.GetString());
            }
            for (const pxr::UsdPrim &child : prim.GetChildren()) {
                if (child.IsA<pxr::UsdVolOpenVDBAsset>()) {
                    try_add_field_prim(child, child.GetName().GetString());
                }
            }

            std::vector<contract::VolumeGridDesc> loaded_grids;
            for (const auto &[fname, disk_path] : vdb_fields) {
                contract::VolumeGridDesc grid;
                std::uint64_t active_vox = 0ull;
                float peak_dens = 0.0f;
                std::string vdb_err;
                if (!read_openvdb_dense_float32(
                        disk_path, fname, local_to_core, _space.meters_per_unit,
                        options.volume_grid_max_dim, grid, &active_vox, &peak_dens, &vdb_err)) {
                    out.diagnostics.push_back(
                        "Failed reading OpenVDB volume " + prim.GetPath().GetString() +
                        ": " + vdb_err);
                    if (options.volume_grid_max_dim == 0u) {
                        out.ok = false;
                        return out;
                    }
                    continue;
                }
                std::uint32_t gdims[3]{};
                if (grid.payload.size() >= 12u) {
                    std::memcpy(gdims, grid.payload.data(), 12u);
                }
                std::cout << "[Vol] Loaded UsdVolVolume " << prim.GetPath().GetString()
                          << ": grid=" << grid.name
                          << " dims=(" << gdims[0] << "," << gdims[1] << "," << gdims[2] << ")"
                          << " active_vox=" << active_vox
                          << " bounds=[(" << grid.bounds_min.x << "," << grid.bounds_min.y << ","
                          << grid.bounds_min.z << ")..(" << grid.bounds_max.x << ","
                          << grid.bounds_max.y << "," << grid.bounds_max.z << ")]"
                          << " max_density=" << peak_dens << "/m\n";
                loaded_grids.push_back(std::move(grid));
            }

            if (loaded_grids.empty()) {
                ++out.stats.skipped_volumes;
                it.PruneChildren();
                continue;
            }

            Vec3f bmin = loaded_grids[0].bounds_min;
            Vec3f bmax = loaded_grids[0].bounds_max;
            for (std::size_t gi = 1u; gi < loaded_grids.size(); ++gi) {
                bmin.x = std::min(bmin.x, loaded_grids[gi].bounds_min.x);
                bmin.y = std::min(bmin.y, loaded_grids[gi].bounds_min.y);
                bmin.z = std::min(bmin.z, loaded_grids[gi].bounds_min.z);
                bmax.x = std::max(bmax.x, loaded_grids[gi].bounds_max.x);
                bmax.y = std::max(bmax.y, loaded_grids[gi].bounds_max.y);
                bmax.z = std::max(bmax.z, loaded_grids[gi].bounds_max.z);
            }

            contract::TriangleMeshDesc vol_mesh;
            vol_mesh.name = prim.GetPath().GetString();
            vol_mesh.positions = {
                {bmin.x, bmin.y, bmin.z},
                {bmax.x, bmin.y, bmin.z},
                {bmax.x, bmax.y, bmin.z},
                {bmin.x, bmax.y, bmin.z},
                {bmin.x, bmin.y, bmax.z},
                {bmax.x, bmin.y, bmax.z},
                {bmax.x, bmax.y, bmax.z},
                {bmin.x, bmax.y, bmax.z}};
            vol_mesh.triangles = {
                {0u, 3u, 2u}, {0u, 2u, 1u},
                {4u, 5u, 6u}, {4u, 6u, 7u},
                {0u, 1u, 5u}, {0u, 5u, 4u},
                {1u, 2u, 6u}, {1u, 6u, 5u},
                {2u, 3u, 7u}, {2u, 7u, 6u},
                {3u, 0u, 4u}, {3u, 4u, 7u}};
            vol_mesh.material_slots = {mat_id};
            vol_mesh.triangle_material_slots.assign(vol_mesh.triangles.size(), 0u);
            vol_mesh.triangle_smooth.assign(vol_mesh.triangles.size(), 0u);
            vol_mesh.volume_grids = std::move(loaded_grids);

            const std::uint64_t ntris = vol_mesh.triangles.size();
            out.stats.logical_triangles += ntris;
            out.stats.emitted_triangles += ntris;

            const contract::GeometryId gid{_next_id++};
            delta.emplace<contract::UpsertGeometry>(gid, std::move(vol_mesh));
            _geometry_ids.try_emplace(prim.GetPath().GetString(), gid);
            ++out.stats.emitted_geometries;

            std::uint32_t inst_vis_mask = contract::all_ray_visibility;
            bool inst_caster = false;
            bool inst_receiver = false;
            resolve_inst_flags(prim, inst_vis_mask, inst_caster, inst_receiver);

            contract::InstanceDesc inst;
            inst.name = prim.GetName().GetString();
            inst.geometry = gid;
            inst.transform = Mat4f{};
            inst.visibility_mask = inst_vis_mask;
            inst.light_links = light_links.links(light_links.group(prim.GetPath()));
            inst.is_caustics_caster = inst_caster;
            inst.is_caustics_receiver = inst_receiver;
            const contract::InstanceId iid{_next_id++};
            delta.emplace<contract::UpsertInstance>(iid, std::move(inst));
            _instance_ids.try_emplace(prim.GetPath().GetString(), iid);
            ++out.stats.emitted_instances;
            reconcile_volumes_hash.add("vol", prim.GetPath().GetString());

            it.PruneChildren();
            continue;
        }

        if (prim.IsA<pxr::UsdGeomCamera>()) {
            auto cam = evaluate_usd_camera_desc(
                sample, xform_cache, prim, _space, options, effective_enable_dof,
                &out.diagnostics);
            if (!cam) { return out; }
            const contract::CameraId cid{_next_id++};
            const std::string ppath = prim.GetPath().GetString();
            delta.emplace<contract::UpsertCamera>(cid, std::move(*cam));
            _camera_ids.emplace(ppath, cid);
            ++out.stats.emitted_cameras;
            if (!first_camera) {
                first_camera = cid;
            }
            if (!options.camera_name.empty() &&
                (prim.GetName().GetString() == options.camera_name ||
                 ppath == options.camera_name)) {
                preferred_camera = cid;
            }
            continue;
        }

        if (is_dome_light(prim)) {
            const pxr::UsdLuxLightAPI dome(prim);
            pxr::GfVec3f col(1.0f, 1.0f, 1.0f);
            float intensity = 1.0f;
            float exposure = 0.0f;
            sample.attribute(dome.GetColorAttr(), &col);
            apply_usd_lux_color_temperature(sample, prim, dome, col);
            sample.attribute(dome.GetIntensityAttr(), &intensity);
            sample.attribute(dome.GetExposureAttr(), &exposure);
            pxr::SdfAssetPath tex_asset;
            std::optional<contract::ImageId> env_img;
            bool is_srgb = false;
            if (sample.attribute(prim.GetAttribute(pxr::TfToken("inputs:texture:file")), &tex_asset)) {
                const auto disk_p = resolve_asset_disk_path(tex_asset, stage_dir);
                if (!disk_p.empty()) {
                    const auto ext = to_lower_ascii(disk_p.extension().string());
                    is_srgb = (ext == ".png" || ext == ".jpg" || ext == ".jpeg" ||
                               ext == ".tga" || ext == ".bmp");
                    env_img = resolve_image_asset_impl(
                        disk_p.string(),
                        is_srgb ? contract::ImageColorSpace::srgb
                                : contract::ImageColorSpace::data,
                        true);
                }
            }
            const Mat4f world_usd = mat4d_to_core_mat4f(
                sample.world(xform_cache, prim));
            const auto lt = usd_light_transform_to_core(_space, world_usd);
            // The light transform already includes the stage basis. Its transpose
            // maps a core ray to light-local USD coordinates, independent of upAxis.
            Mat4f inv_rot{};
            for (int r = 0; r < 3; ++r) {
                for (int c = 0; c < 3; ++c) {
                    inv_rot.elements[static_cast<std::size_t>(c * 4 + r)] =
                        lt.transform.elements[static_cast<std::size_t>(r * 4 + c)];
                }
            }
            // UsdLuxDomeLight has a fixed +Y pole, even on Z-up stages, unless
            // authored as DomeLight_1 or a Houdini/Karma dome carrying HoudiniViewportGuideAPI.
            static const pxr::TfToken kHoudiniGuideSchema("HoudiniViewportGuideAPI");
            static const pxr::TfToken kApiSchemasKey("apiSchemas");
            const auto applied_schemas = prim.GetAppliedSchemas();
            bool houdini_dome_guide = std::find(
                applied_schemas.begin(), applied_schemas.end(),
                kHoudiniGuideSchema) != applied_schemas.end();
            if (!houdini_dome_guide) {
                pxr::SdfTokenListOp api_schemas_op;
                if (prim.GetMetadata(kApiSchemasKey, &api_schemas_op)) {
                    std::vector<pxr::TfToken> composed_apis;
                    api_schemas_op.ApplyOperations(&composed_apis);
                    houdini_dome_guide = std::find(
                        composed_apis.begin(), composed_apis.end(),
                        kHoudiniGuideSchema) != composed_apis.end();
                }
            }
            bool z_pole = false;
            if (!prim.IsA<pxr::UsdLuxDomeLight>() || houdini_dome_guide) {
                pxr::TfToken pole("scene");
                sample.attribute(prim.GetAttribute(pxr::TfToken("poleAxis")), &pole);
                z_pole = pole == "Z" || (pole == "scene" && _space.up_axis == UsdUpAxis::z);
            }
            // Convert to Cycles' (longitude zero, east, north) axes. In USD
            // these are (+Z, +X, +Y) or, with a Z pole, (-Y, +X, +Z).
            Mat4f to_environment{};
            to_environment.elements = {
                0.0f, 1.0f, 0.0f, 0.0f,
                z_pole ? -1.0f : 0.0f, 0.0f, z_pole ? 0.0f : 1.0f, 0.0f,
                z_pole ? 0.0f : 1.0f, 0.0f, z_pole ? 1.0f : 0.0f, 0.0f,
                0.0f, 0.0f, 0.0f, 1.0f};
            const Mat4f m_env = multiply_mat4(to_environment, inv_rot);
            const Vec3f euler = extract_euler_xyz_from_mat4(m_env);

            bool excludes_root = false;
            if (!root_path_str.empty()) {
                if (const auto col_api = pxr::UsdCollectionAPI::Get(
                        prim, pxr::TfToken("lightLink"))) {
                    pxr::SdfPathVector exc;
                    col_api.GetExcludesRel().GetTargets(&exc);
                    for (const auto &ep : exc) {
                        if (ep.GetString() == root_path_str) {
                            excludes_root = true;
                            break;
                        }
                    }
                }
            }

            DomeLightRecord rec;
            rec.name = prim.GetName().GetString();
            rec.prim_path = prim.GetPath().GetString();
            rec.color = {col[0], col[1], col[2]};
            rec.strength = intensity * std::exp2(exposure);
            rec.image = env_img;
            rec.is_srgb = is_srgb;
            rec.rotation_rad = euler;
            const auto rays = ray_visibility.resolve(sample, prim);
            rec.cam_vis = rays.primary ? rays.primary : render_light_geometry(sample, prim);
            rec.lighting.visibility_mask = rays.resolved(rec.camera_visible());
            sample.attribute(dome.GetDiffuseAttr(), &rec.lighting.diffuse);
            sample.attribute(dome.GetSpecularAttr(), &rec.lighting.specular);
            if (const auto shadow = prim.GetAttribute(pxr::TfToken("inputs:shadow:enable"))) {
                sample.attribute(shadow, &rec.lighting.cast_shadow);
            }
            rec.excludes_root = excludes_root;
            domes.push_back(std::move(rec));
            continue;
        }

        if (prim.IsA<pxr::UsdLuxRectLight>() ||
            prim.IsA<pxr::UsdLuxDiskLight>() ||
            prim.IsA<pxr::UsdLuxSphereLight>() ||
            prim.IsA<pxr::UsdLuxCylinderLight>() ||
            prim.IsA<pxr::UsdLuxDistantLight>()) {
            const std::string lname = prim.GetName().GetString();
            const std::string ppath = prim.GetPath().GetString();
            if (!disable_light_tokens.empty()) {
                const std::string lname_lo = to_lower_ascii(lname);
                bool disabled = false;
                for (const auto &dtok : disable_light_tokens) {
                    if (!dtok.empty() &&
                        lname_lo.find(to_lower_ascii(dtok)) != std::string::npos) {
                        disabled = true;
                        break;
                    }
                }
                if (disabled) {
                    continue;
                }
            }
            bool is_caustics_light = false;
            if (!caustics_light_tokens.empty()) {
                if (caustics_lights_all) {
                    is_caustics_light = true;
                } else {
                    const std::string lname_lo = to_lower_ascii(lname);
                    for (const auto &ctok : caustics_light_tokens) {
                        if (lname_lo == to_lower_ascii(ctok)) {
                            is_caustics_light = true;
                            break;
                        }
                    }
                }
            }
            bool photon_only = false;
            if (!photon_only_matches.empty()) {
                for (const auto &key : {lname, ppath}) {
                    const auto match = photon_only_matches.find(key);
                    if (match == photon_only_matches.end()) { continue; }
                    ++match->second;
                    photon_only = true;
                }
            }
            auto opt_light = evaluate_usd_analytic_light(
                sample, xform_cache, prim, _space, options, ray_visibility,
                is_caustics_light, photon_only, &out.diagnostics);
            if (!opt_light) {
                continue;
            }
            const contract::LightId lid{_next_id++};
            delta.emplace<contract::UpsertLight>(lid, std::move(*opt_light));
            _light_ids.emplace(ppath, lid);
            if (options.retain_stage_for_animation) {
                emitted_lights_for_anim.push_back(AnimatedLightEntry{
                    .prim_path = prim.GetPath(),
                    .id = lid,
                    .is_caustics_light = is_caustics_light,
                    .photon_only = photon_only});
            }
            ++out.stats.emitted_lights;
            continue;
        }

        if (prim.IsA<pxr::UsdGeomMesh>()) {
            const pxr::UsdGeomMesh mesh_schema(prim);
            const auto resolved_mat = resolve_bound_material(prim, prepared_mesh(prim));
            const auto bindings = resolve_face_bindings(prim, resolved_mat);
            const contract::MaterialId mat_id = resolved_mat.id;
            const pxr::GfMatrix4d prim_world_gf =
                sample.world(xform_cache, prim);
            const Mat4f world_usd = mat4d_to_core_mat4f(prim_world_gf);
            const Mat4f world_core = usd_transform_to_core(_space, world_usd);
            std::uint32_t inst_vis_mask = contract::all_ray_visibility;
            bool inst_caster = false;
            bool inst_receiver = false;
            resolve_inst_flags(prim, inst_vis_mask, inst_caster, inst_receiver);

            const auto convert_merged_mesh = [&](const Mat4f &bake, ProtoGroup *group = nullptr,
                                                 const pxr::UsdPrim &proto = {},
                                                 const std::string &key = {}) {
                if (parallel_meshes && independent_domain(mat_id, bindings, resolved_mat.disp)) {
                    pxr::VtIntArray indices;
                    if (sample.attribute(mesh_schema.GetFaceVertexIndicesAttr(), &indices) &&
                        !indices.empty() && indices.size() <= max_batch_corners) {
                        if (pending_meshes.size() == mesh_batch_size ||
                            pending_corners + indices.size() > max_batch_corners) {
                            flush_meshes();
                        }
                        pending_meshes.push_back({group, prim, proto, key, bake, world_core,
                                                  mat_id, bindings, inst_vis_mask, inst_caster, inst_receiver});
                        pending_corners += indices.size();
                        return;
                    }
                }
                flush_meshes();
                contract::TriangleMeshDesc mesh;
                if (!convert_mesh_data(
                        mesh_schema, &bake, world_core, mat_id, resolved_mat.disp, bindings, mesh)) {
                    return;
                }
                if (group) {
                    append_prototype(*group, prim, proto, key, mesh);
                } else {
                    append_static(prim, mat_id, inst_vis_mask, inst_caster, inst_receiver, std::move(mesh));
                }
            };
            // A volume stack distinguishes closed objects even when they share
            // a material. Merging them into one instance loses the identity
            // needed for exit events and for matching eye and light media.
            const bool volume_boundary = volume_materials.contains(mat_id.value) ||
                std::any_of(bindings.begin(), bindings.end(), [&](const auto &binding) {
                    return volume_materials.contains(binding.material.value);
                });
            const bool can_pre_subdiv_dedup =
                options.share_identical_meshes &&
                !prim.IsInstanceProxy() &&
                !volume_boundary &&
                !(options.enable_displacement && resolved_mat.disp.enabled);
            if (can_pre_subdiv_dedup) {
                RawCageKey cand;
                if (!read_raw_cage(mesh_schema, mat_id, bindings, cand)) {
                    continue;
                }
                const std::uint64_t h = hash_raw_cage(cand);
                auto &cands = pre_subdiv_buckets[h];
                std::optional<std::size_t> found;
                for (const std::size_t gi : cands) {
                    if (raw_cage_equal(pre_subdiv_groups[gi].key, cand)) {
                        found = gi;
                        break;
                    }
                }
                const float occ_scale = max_axis_scale(world_core);
                const contract::GeometryId reserved_gid{_next_id++};
                const contract::InstanceId reserved_iid{_next_id++};
                PreSubdivOccurrence occ{
                    .prim = prim,
                    .prim_path = prim.GetPath().GetString(),
                    .name = prim.GetName().GetString(),
                    .iid = reserved_iid,
                    .visibility_mask = inst_vis_mask,
                    .light_links = light_links.links(light_links.group(prim.GetPath())),
                    .is_caustics_caster = inst_caster,
                    .is_caustics_receiver = inst_receiver};
                if (found) {
                    auto &grp = pre_subdiv_groups[*found];
                    grp.placements.push_back(world_core);
                    grp.occurrences.push_back(std::move(occ));
                    if (occ_scale > grp.max_scale) {
                        grp.max_scale = occ_scale;
                        grp.largest_world_core = world_core;
                    }
                } else {
                    const std::size_t gi = pre_subdiv_groups.size();
                    PreSubdivGroup grp;
                    grp.key = std::move(cand);
                    grp.first_mesh = mesh_schema;
                    grp.gid = reserved_gid;
                    grp.mat_id = mat_id;
                    grp.disp_spec = resolved_mat.disp;
                    grp.bindings = bindings;
                    grp.largest_world_core = world_core;
                    grp.max_scale = occ_scale;
                    grp.placements.push_back(world_core);
                    grp.occurrences.push_back(std::move(occ));
                    pre_subdiv_groups.push_back(std::move(grp));
                    cands.push_back(gi);
                }
                continue;
            }
            const bool anim_unmerged =
                options.retain_stage_for_animation &&
                world_transform_might_be_time_varying(prim);
            if (!options.merge_static_meshes || volume_boundary || anim_unmerged) {
                std::string proto_key = prim.GetPath().GetString();
                if (prim.IsInstanceProxy()) {
                    if (const auto proto_prim = prim.GetPrimInPrototype();
                        proto_prim) {
                        proto_key = proto_prim.GetPath().GetString() + uv_key(mat_id, bindings);
                        if (!bindings.empty()) {
                            proto_key += "|m=" + std::to_string(mat_id.value);
                            for (const auto &binding : bindings) {
                                proto_key += "," + std::to_string(binding.material.value);
                            }
                        }
                    }
                }
                contract::GeometryId gid{};
                std::uint64_t mesh_tris = 0u;
                if (const auto git = prototype_geometries.find(proto_key);
                    git != prototype_geometries.end()) {
                    gid = git->second;
                } else {
                    contract::TriangleMeshDesc mesh;
                    mesh.name = prim.GetName().GetString();
                    if (!convert_mesh_data(
                            mesh_schema, nullptr, world_core, mat_id, resolved_mat.disp, bindings, mesh)) {
                        continue;
                    }
                    mesh_tris = mesh.triangles.size();
                    out.stats.logical_triangles += mesh_tris;
                    gid = contract::GeometryId{_next_id++};
                    std::optional<contract::GeometryId> shared;
                    if (options.share_identical_meshes && !prim.IsInstanceProxy() &&
                        !volume_boundary && !(options.enable_displacement && resolved_mat.disp.enabled)) {
                        shared = static_meshes.find_or_record(delta, mesh);
                    }
                    if (shared) {
                        gid = *shared;
                    } else {
                        out.stats.emitted_triangles += mesh_tris;
                        delta.emplace<contract::UpsertGeometry>(gid, std::move(mesh));
                        ++out.stats.emitted_geometries;
                    }
                    _geometry_ids.try_emplace(proto_key, gid);
                    prototype_geometries.emplace(proto_key, gid);
                }
                ++out.stats.logical_meshes;
                reconcile_non_pi_meshes_hash.add("mesh", prim.GetPath().GetString());

                contract::InstanceDesc inst;
                inst.name = prim.GetName().GetString();
                inst.geometry = gid;
                inst.transform = world_core;
                inst.visibility_mask = inst_vis_mask;
                inst.light_links = light_links.links(light_links.group(prim.GetPath()));
                inst.is_caustics_caster = inst_caster;
                inst.is_caustics_receiver = inst_receiver;
                if (prim.IsInstanceProxy() && bindings.empty()) {
                    inst.material_overrides = {mat_id};
                }
                const contract::InstanceId iid{_next_id++};
                delta.emplace<contract::UpsertInstance>(iid, std::move(inst));
                _instance_ids.emplace(prim.GetPath().GetString(), iid);
                ++out.stats.emitted_instances;
            } else if (prim.IsInstanceProxy()) {
                pxr::UsdPrim anc = prim.GetParent();
                while (anc && !anc.IsInstance()) {
                    anc = anc.GetParent();
                }
                pxr::UsdPrim proto = anc ? anc.GetPrototype() : pxr::UsdPrim();
                double det = 0.0;
                pxr::GfMatrix4d inst_inv(1.0);
                pxr::GfMatrix4d inst_world_gf(1.0);
                if (anc && proto) {
                    inst_world_gf = sample.world(xform_cache, anc);
                    inst_inv = inst_world_gf.GetInverse(&det);
                }
                if (!anc || !proto || std::abs(det) <= 1.0e-18) {
                    convert_merged_mesh(world_core);
                    continue;
                }

                const auto proto_prim = prim.GetPrimInPrototype();
                const bool separate = proto_prim && split_proxy_meshes.contains(proto_prim.GetPath());
                const std::string proto_key =
                    (separate ? proto_prim : proto).GetPath().GetString() +
                    (separate ? uv_key(mat_id, bindings) : std::string{});
                const std::string inst_root_path =
                    (separate ? prim : anc).GetPath().GetString();
                const std::string sub_key =
                    proto_prim ? proto_prim.GetPath().GetString()
                               : prim.GetPath().GetString();

                auto [pg_it, pg_inserted] =
                    proto_groups.try_emplace(proto_key);
                ProtoGroup &pg = pg_it->second;
                if (pg_inserted) {
                    pg.proto_key = proto_key;
                    prototype_order.push_back(&pg);
                }

                std::size_t inst_idx = 0u;
                if (const auto iit = pg.instance_index_by_path.find(inst_root_path);
                    iit != pg.instance_index_by_path.end()) {
                    inst_idx = iit->second;
                } else {
                    inst_idx = pg.instances.size();
                    pg.instance_index_by_path.emplace(inst_root_path, inst_idx);
                    pg.instances.push_back(ProtoInstanceRec{
                        .inst_root_path = inst_root_path,
                        .world_core = usd_transform_to_core(
                            _space, mat4d_to_core_mat4f(inst_world_gf)),
                        .visibility_mask = inst_vis_mask,
                        .is_caustics_caster = inst_caster,
                        .is_caustics_receiver = inst_receiver,
                        .bucket_slot_overrides = {}});
                }

                // A later placement reads the first one's sub-mesh slots.
                if (inst_idx != 0u && !pending_meshes.empty() &&
                    std::any_of(pending_meshes.begin(), pending_meshes.end(),
                                [&](const PendingMesh &p) { return p.group == &pg; })) {
                    flush_meshes();
                }
                if (inst_idx == 0u) {
                    const pxr::GfMatrix4d rel_gf = prim_world_gf * inst_inv;
                    const Mat4f rel_mat = mat4d_to_core_mat4f(rel_gf);
                    convert_merged_mesh(rel_mat, &pg, proto, sub_key);
                } else {
                    if (const auto sit = pg.sub_mesh_slots.find(sub_key);
                        sit != pg.sub_mesh_slots.end()) {
                        const ProtoSubSlot &ss = sit->second;
                        ++out.stats.logical_meshes;
                        out.stats.logical_triangles += ss.tri_count;
                        reconcile_non_pi_meshes_hash.add("mesh", prim.GetPath().GetString());
                        if (ss.slot_count != 1u + bindings.size()) {
                            subset_error(prim, "prototype subset count changed");
                            continue;
                        }
                        const auto &defaults = pg.buckets[ss.bucket_idx].default_material_slots;
                        for (std::uint32_t k = 0; k < ss.slot_count; ++k) {
                            const auto material = k ? bindings[k - 1u].material : mat_id;
                            const auto slot = ss.slot_idx + k;
                            if (material != defaults[slot]) {
                                pg.instances[inst_idx].bucket_slot_overrides[ss.bucket_idx][slot] = material;
                            }
                        }
                    } else {
                        convert_merged_mesh(world_core);
                    }
                }
            } else {
                convert_merged_mesh(world_core);
            }
        }
    }

    flush_meshes();
    constexpr std::size_t pre_subdiv_chunk_size = 64u;
    for (std::size_t base = 0u; base < pre_subdiv_groups.size(); base += pre_subdiv_chunk_size) {
        const std::size_t chunk = std::min(pre_subdiv_chunk_size, pre_subdiv_groups.size() - base);
        const bool can_parallel_chunk = parallel_meshes && !options.enable_ptex_textures &&
            std::all_of(pre_subdiv_groups.begin() + static_cast<std::ptrdiff_t>(base),
                        pre_subdiv_groups.begin() + static_cast<std::ptrdiff_t>(base + chunk),
                        [&](const PreSubdivGroup &g) {
                            return independent_domain(g.mat_id, g.bindings, g.disp_spec);
                        });
        auto emit_group = [&](PreSubdivGroup &group, contract::TriangleMeshDesc &&mesh) {
            const std::uint64_t mesh_tris = mesh.triangles.size();
            const std::uint64_t n_occ = group.occurrences.size();
            out.stats.logical_meshes += n_occ;
            out.stats.logical_triangles += mesh_tris * n_occ;
            contract::GeometryId gid = group.gid;
            if (const auto shared = static_meshes.find_or_record(delta, mesh)) {
                gid = *shared;
            } else {
                out.stats.emitted_triangles += mesh_tris;
                delta.emplace<contract::UpsertGeometry>(gid, std::move(mesh));
                ++out.stats.emitted_geometries;
            }
            _geometry_ids.try_emplace(group.occurrences.front().prim_path, gid);
            for (std::size_t oi = 0u; oi < group.occurrences.size(); ++oi) {
                const auto &occ = group.occurrences[oi];
                reconcile_non_pi_meshes_hash.add("mesh", occ.prim_path);
                contract::InstanceDesc inst;
                inst.name = occ.name;
                inst.geometry = gid;
                inst.transform = group.placements[oi];
                inst.visibility_mask = occ.visibility_mask;
                inst.light_links = occ.light_links;
                inst.is_caustics_caster = occ.is_caustics_caster;
                inst.is_caustics_receiver = occ.is_caustics_receiver;
                delta.emplace<contract::UpsertInstance>(occ.iid, std::move(inst));
                _instance_ids.emplace(occ.prim_path, occ.iid);
                ++out.stats.emitted_instances;
            }
        };
        std::vector<std::uint8_t> singleton_merge(chunk, 0u);
        if (options.merge_static_meshes) {
            for (std::size_t k = 0u; k < chunk; ++k) {
                const auto &group = pre_subdiv_groups[base + k];
                if (group.occurrences.size() == 1u &&
                    !(options.retain_stage_for_animation &&
                      world_transform_might_be_time_varying(group.occurrences.front().prim))) {
                    singleton_merge[k] = 1u;
                }
            }
        }
        if (can_parallel_chunk) {
            std::vector<contract::TriangleMeshDesc> meshes(chunk);
            std::vector<MeshReport> reports(chunk);
            std::vector<std::uint8_t> valid(chunk, 0u);
            const auto convert_group = [&](std::size_t k, MeshReport *rep) {
                auto &group = pre_subdiv_groups[base + k];
                if (group.occurrences.empty()) {
                    return;
                }
                meshes[k].name = group.occurrences.front().name;
                const bool bake_single = (singleton_merge[k] != 0u);
                const Mat4f *bake_ptr = bake_single ? &group.placements.front() : nullptr;
                const std::span<const Mat4f> placements =
                    bake_single ? std::span<const Mat4f>{}
                                : std::span<const Mat4f>{group.placements};
                valid[k] = convert_mesh_data(
                    group.first_mesh, bake_ptr, group.largest_world_core,
                    group.mat_id, group.disp_spec, group.bindings, meshes[k],
                    false, rep, placements) ? 1u : 0u;
            };
            bool retry = false;
            try {
                psycles::parallel_for(chunk, [&](std::size_t k) {
                    convert_group(k, &reports[k]);
                });
            } catch (const std::bad_alloc &) {
                for (std::size_t k = 0u; k < chunk; ++k) {
                    meshes[k] = {};
                    reports[k] = {};
                    valid[k] = 0u;
                }
                retry = true;
            }
            for (std::size_t k = 0u; k < chunk; ++k) {
                auto &group = pre_subdiv_groups[base + k];
                if (group.occurrences.empty()) {
                    continue;
                }
                if (retry) {
                    convert_group(k, &reports[k]);
                }
                merge_mesh_report(reports[k]);
                if (valid[k] != 0u) {
                    if (singleton_merge[k] != 0u) {
                        const auto &occ = group.occurrences.front();
                        append_static(
                            occ.prim, group.mat_id, occ.visibility_mask,
                            occ.is_caustics_caster, occ.is_caustics_receiver,
                            std::move(meshes[k]));
                    } else {
                        emit_group(group, std::move(meshes[k]));
                    }
                }
                meshes[k] = {};
            }
        } else {
            for (std::size_t k = 0u; k < chunk; ++k) {
                auto &group = pre_subdiv_groups[base + k];
                if (group.occurrences.empty()) {
                    continue;
                }
                contract::TriangleMeshDesc mesh;
                mesh.name = group.occurrences.front().name;
                const bool bake_single = (singleton_merge[k] != 0u);
                const Mat4f *bake_ptr = bake_single ? &group.placements.front() : nullptr;
                const std::span<const Mat4f> placements =
                    bake_single ? std::span<const Mat4f>{}
                                : std::span<const Mat4f>{group.placements};
                if (!convert_mesh_data(
                        group.first_mesh, bake_ptr, group.largest_world_core,
                        group.mat_id, group.disp_spec, group.bindings, mesh,
                        false, nullptr, placements)) {
                    continue;
                }
                if (bake_single) {
                    const auto &occ = group.occurrences.front();
                    append_static(
                        occ.prim, group.mat_id, occ.visibility_mask,
                        occ.is_caustics_caster, occ.is_caustics_receiver,
                        std::move(mesh));
                } else {
                    emit_group(group, std::move(mesh));
                }
            }
        }
    }
    pre_subdiv_groups.clear();
    pre_subdiv_buckets.clear();
    profile.finish("traversal");
    for (const auto &[key, matches] : photon_only_matches) {
        if (matches != 1u) {
            out.diagnostics.emplace_back("Photon-only light '" + key + "' matched " +
                std::to_string(matches) + " analytic lights. Use a unique, active USD path.");
            out.ok = false;
            return out;
        }
    }
    // Flush prototype-merged instance groups before world-space merge_buckets so
    // small singleton instanceable prims can fold into spatial cell buckets.
    auto compact_mesh_material_slots = [](TriangleMeshDesc &mesh,
                                          const std::vector<MaterialId> &slots) {
        mesh.material_slots.clear();
        std::unordered_map<std::uint64_t, std::uint32_t> slot_map;
        std::vector<std::uint32_t> remap(slots.size(), 0u);
        for (std::size_t i = 0u; i < slots.size(); ++i) {
            const MaterialId m = slots[i];
            if (const auto it = slot_map.find(m.value); it != slot_map.end()) {
                remap[i] = it->second;
            } else {
                const auto idx = static_cast<std::uint32_t>(mesh.material_slots.size());
                mesh.material_slots.push_back(m);
                slot_map.emplace(m.value, idx);
                remap[i] = idx;
            }
        }
        for (std::uint32_t &ts : mesh.triangle_material_slots) {
            if (ts < remap.size()) {
                ts = remap[ts];
            } else if (!remap.empty()) {
                ts = 0u;
            }
        }
    };

    for (auto *group : prototype_order) {
        auto &pg = *group;
        if (pg.instances.empty()) {
            continue;
        }
        if (pg.instances.size() == 1u) {
            const auto &inst_rec = pg.instances[0];
            for (std::size_t b_idx = 0u; b_idx < pg.buckets.size(); ++b_idx) {
                auto &b = pg.buckets[b_idx];
                if (b.mesh.triangles.empty()) {
                    continue;
                }
                std::vector<MaterialId> eff_slots = b.default_material_slots;
                if (const auto ov_it = inst_rec.bucket_slot_overrides.find(b_idx);
                    ov_it != inst_rec.bucket_slot_overrides.end()) {
                    for (const auto &[s_idx, mid] : ov_it->second) {
                        if (s_idx < eff_slots.size()) {
                            eff_slots[s_idx] = mid;
                        }
                    }
                }
                compact_mesh_material_slots(b.mesh, eff_slots);
                if (b.has_uvs && !b.mesh.uv_layers.contains("st")) {
                    b.mesh.uv_layers["st"] = b.mesh.uv;
                }

                if (b.mesh.triangles.size() < 65536u) {
                    const Mat4f &xf = inst_rec.world_core;
                    for (auto &p : b.mesh.positions) {
                        p = transform_point_mat4(xf, p);
                    }
                    if (!b.mesh.normals.values.empty()) {
                        const auto nmat = normal_matrix_3x3(xf);
                        for (auto &n : b.mesh.normals.values) {
                            n = transform_normal_3x3(nmat, n);
                        }
                    }
                    if (mat3_determinant_mat4(xf) < 0.0f) {
                        const std::size_t ntris = b.mesh.triangles.size();
                        for (std::size_t ti = 0u; ti < ntris; ++ti) {
                            auto &tri = b.mesh.triangles[ti];
                            std::swap(tri[1], tri[2]);
                            if (b.mesh.normals.domain == MeshAttributeDomain::corner &&
                                ti * 3u + 2u < b.mesh.normals.values.size()) {
                                std::swap(b.mesh.normals.values[ti * 3u + 1u],
                                          b.mesh.normals.values[ti * 3u + 2u]);
                            }
                            if (b.mesh.uv.domain == MeshAttributeDomain::corner &&
                                ti * 3u + 2u < b.mesh.uv.values.size()) {
                                std::swap(b.mesh.uv.values[ti * 3u + 1u],
                                          b.mesh.uv.values[ti * 3u + 2u]);
                            }
                            if (b.mesh.ptex_uv.domain == MeshAttributeDomain::corner &&
                                ti * 3u + 2u < b.mesh.ptex_uv.values.size()) {
                                std::swap(b.mesh.ptex_uv.values[ti * 3u + 1u],
                                          b.mesh.ptex_uv.values[ti * 3u + 2u]);
                            }
                        }
                        const auto flip_layers = [](auto &layers) {
                            for (auto &[name, attr] : layers) {
                                if (attr.domain != MeshAttributeDomain::corner) continue;
                                for (std::size_t i = 0; i + 2 < attr.values.size(); i += 3u) {
                                    std::swap(attr.values[i+1u], attr.values[i+2u]);
                                }
                            }
                        };
                        flip_layers(b.mesh.uv_layers);
                        flip_layers(b.mesh.color_attributes);
                    }
                    const MaterialId fb_mat = b.mesh.material_slots.empty()
                                                  ? default_mat_id
                                                  : b.mesh.material_slots[0];
                    append_to_merge_buckets(
                        std::move(b.mesh), fb_mat, inst_rec.inst_root_path,
                        inst_rec.visibility_mask,
                        inst_rec.is_caustics_caster,
                        inst_rec.is_caustics_receiver);
                } else {
                    std::vector<TriangleMeshDesc> parts;
                    split_oversized_mesh(std::move(b.mesh), parts);
                    for (std::size_t p_idx = 0u; p_idx < parts.size(); ++p_idx) {
                        auto &part = parts[p_idx];
                        if (b.has_uvs && !part.uv_layers.contains("st")) {
                            part.uv_layers["st"] = part.uv;
                        }
                        const std::uint64_t ntris = part.triangles.size();
                        out.stats.emitted_triangles += ntris;
                        const contract::GeometryId gid{_next_id++};
                        delta.emplace<contract::UpsertGeometry>(gid, std::move(part));
                        const std::string reg_gid_key =
                            p_idx == 0u ? pg.proto_key
                                        : (pg.proto_key + "_part" + std::to_string(p_idx));
                        _geometry_ids.try_emplace(reg_gid_key, gid);
                        ++out.stats.emitted_geometries;

                        contract::InstanceDesc inst;
                        inst.name =
                            p_idx == 0u
                                ? inst_rec.inst_root_path
                                : (inst_rec.inst_root_path + "_part" + std::to_string(p_idx));
                        inst.geometry = gid;
                        inst.transform = inst_rec.world_core;
                        inst.visibility_mask = inst_rec.visibility_mask;
                        inst.light_links = light_links.links(light_links.group(inst_rec.inst_root_path));
                        inst.is_caustics_caster = inst_rec.is_caustics_caster;
                        inst.is_caustics_receiver = inst_rec.is_caustics_receiver;
                        const contract::InstanceId iid{_next_id++};
                        delta.emplace<contract::UpsertInstance>(iid, std::move(inst));
                        const std::string reg_iid_key =
                            p_idx == 0u
                                ? inst_rec.inst_root_path
                                : (inst_rec.inst_root_path + "_part" + std::to_string(p_idx));
                        _instance_ids.try_emplace(reg_iid_key, iid);
                        ++out.stats.emitted_instances;
                    }
                }
            }
            continue;
        }

        for (std::size_t b_idx = 0u; b_idx < pg.buckets.size(); ++b_idx) {
            auto &b = pg.buckets[b_idx];
            if (b.mesh.triangles.empty()) {
                continue;
            }
            struct VariantGroup {
                std::vector<MaterialId> eff_slots;
                std::vector<std::size_t> inst_indices;
            };
            std::map<std::vector<std::uint64_t>, VariantGroup> variants;
            for (std::size_t i_idx = 0u; i_idx < pg.instances.size(); ++i_idx) {
                std::vector<MaterialId> eff = b.default_material_slots;
                if (const auto ov_it = pg.instances[i_idx].bucket_slot_overrides.find(b_idx);
                    ov_it != pg.instances[i_idx].bucket_slot_overrides.end()) {
                    for (const auto &[s_idx, mid] : ov_it->second) {
                        if (s_idx < eff.size()) {
                            eff[s_idx] = mid;
                        }
                    }
                }
                std::vector<std::uint64_t> key;
                key.reserve(eff.size());
                for (const MaterialId m : eff) {
                    key.push_back(m.value);
                }
                auto &vg = variants[key];
                if (vg.eff_slots.empty()) {
                    vg.eff_slots = std::move(eff);
                }
                vg.inst_indices.push_back(i_idx);
            }

            const std::size_t num_variants = variants.size();
            std::size_t v_idx = 0u;
            for (auto &[v_key, vg] : variants) {
                static_cast<void>(v_key);
                TriangleMeshDesc emitted =
                    (v_idx + 1u == num_variants) ? std::move(b.mesh) : b.mesh;
                compact_mesh_material_slots(emitted, vg.eff_slots);
                std::vector<TriangleMeshDesc> parts;
                split_oversized_mesh(std::move(emitted), parts);
                for (std::size_t p_idx = 0u; p_idx < parts.size(); ++p_idx) {
                    auto &part = parts[p_idx];
                    if (b.has_uvs && !part.uv_layers.contains("st")) {
                        part.uv_layers["st"] = part.uv;
                    }
                    const std::uint64_t ntris = part.triangles.size();
                    out.stats.emitted_triangles += ntris;
                    const contract::GeometryId gid{_next_id++};
                    delta.emplace<contract::UpsertGeometry>(gid, std::move(part));
                    const std::string reg_gid_key =
                        p_idx == 0u ? pg.proto_key
                                    : (pg.proto_key + "_part" + std::to_string(p_idx));
                    _geometry_ids.try_emplace(reg_gid_key, gid);
                    ++out.stats.emitted_geometries;

                    for (const std::size_t i_idx : vg.inst_indices) {
                        const auto &inst_rec = pg.instances[i_idx];
                        contract::InstanceDesc inst;
                        inst.name =
                            p_idx == 0u
                                ? inst_rec.inst_root_path
                                : (inst_rec.inst_root_path + "_part" + std::to_string(p_idx));
                        inst.geometry = gid;
                        inst.transform = inst_rec.world_core;
                        inst.visibility_mask = inst_rec.visibility_mask;
                        inst.light_links = light_links.links(light_links.group(inst_rec.inst_root_path));
                        inst.is_caustics_caster = inst_rec.is_caustics_caster;
                        inst.is_caustics_receiver = inst_rec.is_caustics_receiver;
                        const contract::InstanceId iid{_next_id++};
                        delta.emplace<contract::UpsertInstance>(iid, std::move(inst));
                        const std::string reg_iid_key =
                            p_idx == 0u
                                ? inst_rec.inst_root_path
                                : (inst_rec.inst_root_path + "_part" + std::to_string(p_idx));
                        _instance_ids.try_emplace(reg_iid_key, iid);
                        ++out.stats.emitted_instances;
                    }
                }
                ++v_idx;
            }
        }
    }

    profile.finish("prototype_flush");
    // Flush merged static mesh buckets.
    for (auto &[key, bucket_vec] : merge_buckets) {
        (void)key;
        for (auto &b : bucket_vec) {
            if (b.mesh.triangles.empty()) {
                continue;
            }
            if (b.has_uvs && !b.mesh.uv_layers.contains("st")) {
                b.mesh.uv_layers["st"] = b.mesh.uv;
            }
            out.stats.emitted_triangles += b.mesh.triangles.size();
            const contract::GeometryId gid{_next_id++};
            const contract::InstanceId iid{_next_id++};
            const std::string reg_key =
                (b.prim_count == 1u) ? b.first_prim_path : b.name;
            delta.emplace<contract::UpsertGeometry>(gid, std::move(b.mesh));
            _geometry_ids.emplace(reg_key, gid);
            ++out.stats.emitted_geometries;

            contract::InstanceDesc inst;
            inst.name = reg_key;
            inst.geometry = gid;
            inst.transform = Mat4f{};
            inst.visibility_mask = b.visibility_mask;
            inst.light_links = light_links.links(key.light_group);
            inst.is_caustics_caster = b.is_caustics_caster;
            inst.is_caustics_receiver = b.is_caustics_receiver;
            delta.emplace<contract::UpsertInstance>(iid, std::move(inst));
            _instance_ids.try_emplace(reg_key, iid);
            ++out.stats.emitted_instances;
        }
    }

    profile.finish("static_mesh_flush");
    // Expand PointInstancers (F3) with prototype caching, nested PI recursion (max depth 4),
    // optional APPROX camera-frustum culling, and hard TLAS instance limit enforcement.
    if (!pending_instancers.empty()) {
        const bool parallel_proto_materials = profile.fast_materials && !debug_mat_id &&
            UsdLoadProfile::enabled("PSYCLES_USD_PROTO_MATERIALS");
        struct ProtoCurveRec {
            std::vector<contract::GeometryId> chunk_gids;
            pxr::GfMatrix4d rel_gf{1.0};
            std::uint32_t vis_mask{contract::all_ray_visibility};
            bool caster{false};
            bool receiver{false};
        };
        struct ProtoNestedPiRec {
            pxr::UsdPrim prim;
            pxr::GfMatrix4d rel_gf{1.0};
            std::uint32_t vis_mask{contract::all_ray_visibility};
            bool caster{false};
            bool receiver{false};
        };
        struct ProtoExtraMesh {
            contract::TriangleMeshDesc mesh;
            std::optional<contract::GeometryId> gid;
            std::uint32_t vis_mask{contract::all_ray_visibility};
            bool caster{false};
            bool receiver{false};
        };
        struct PreparedProto {
            bool built{false};
            bool has_mesh{false};
            std::optional<contract::TriangleMeshDesc> merged_mesh;
            std::optional<contract::GeometryId> mesh_gid;
            std::uint32_t mesh_vis_mask{contract::all_ray_visibility};
            bool mesh_caster{false};
            bool mesh_receiver{false};
            std::vector<ProtoExtraMesh> extra_meshes;
            std::vector<ProtoCurveRec> curves;
            std::vector<ProtoNestedPiRec> nested_pis;
            Vec3f bound_center_local{0.0f, 0.0f, 0.0f};
            float bound_radius_local{0.0f};
            bool has_bounds{false};
            Vec3f local_bmin{0.0f, 0.0f, 0.0f};
            Vec3f local_bmax{0.0f, 0.0f, 0.0f};
            bool has_local_aabb{false};
            bool partition_eligible{false};
        };
        std::unordered_map<std::string, PreparedProto> prepared_protos;
        pxr::UsdGeomBBoxCache bbox_cache(
            sample.time(),
            purposes.tokens());

        struct ProtoBoundInfo {
            Vec3f center_local{0.0f, 0.0f, 0.0f};
            float radius_local{0.0f};
            bool has_bounds{false};
        };
        std::unordered_map<std::string, ProtoBoundInfo> proto_bounds_cache;
        auto get_proto_bounds = [&](const pxr::UsdPrim &proto_prim) -> ProtoBoundInfo {
            if (!proto_prim) {
                return {};
            }
            const std::string pkey = proto_prim.GetPath().GetString();
            if (const auto bit = proto_bounds_cache.find(pkey);
                bit != proto_bounds_cache.end()) {
                return bit->second;
            }
            ProtoBoundInfo info;
            const pxr::GfBBox3d bbox =
                bbox_cache.ComputeUntransformedBound(proto_prim);
            const pxr::GfRange3d brange = bbox.ComputeAlignedRange();
            if (!brange.IsEmpty()) {
                const pxr::GfVec3d bmin = brange.GetMin();
                const pxr::GfVec3d bmax = brange.GetMax();
                const pxr::GfVec3d bc = 0.5 * (bmin + bmax);
                const pxr::GfVec3d be = 0.5 * (bmax - bmin);
                info.center_local = Vec3f{
                    static_cast<float>(bc[0]),
                    static_cast<float>(bc[1]),
                    static_cast<float>(bc[2])};
                info.radius_local = static_cast<float>(be.GetLength());
                info.has_bounds = true;
            }
            proto_bounds_cache.emplace(pkey, info);
            return info;
        };

        auto max_core_scale_fn = [](const Mat4f &m) noexcept {
            const float sx = std::sqrt(
                m.elements[0] * m.elements[0] +
                m.elements[1] * m.elements[1] +
                m.elements[2] * m.elements[2]);
            const float sy = std::sqrt(
                m.elements[4] * m.elements[4] +
                m.elements[5] * m.elements[5] +
                m.elements[6] * m.elements[6]);
            const float sz = std::sqrt(
                m.elements[8] * m.elements[8] +
                m.elements[9] * m.elements[9] +
                m.elements[10] * m.elements[10]);
            return std::max({sx, sy, sz});
        };

        auto placement_lod_metric = [&](const pxr::GfMatrix4d &inst_world_gf,
                                        const ProtoBoundInfo &pb) noexcept -> float {
            const Mat4f inst_core = usd_transform_to_core(
                _space, mat4d_to_core_mat4f(inst_world_gf));
            const float scale = max_core_scale_fn(inst_core);
            if (!pi_cam_view.valid) {
                return scale;
            }
            const Vec3f c_core = pb.has_bounds
                ? transform_point_mat4(inst_core, pb.center_local)
                : Vec3f{
                      inst_core.elements[12u],
                      inst_core.elements[13u],
                      inst_core.elements[14u]};
            const float r_core = pb.has_bounds ? (pb.radius_local * scale) : 0.0f;
            const Vec3f c_cam = transform_point_mat4(pi_cam_view.world_to_camera, c_core);
            if (-c_cam.z + r_core > 0.0f) {
                const float depth_m = std::max(
                    -c_cam.z - r_core, std::max(pi_cam_view.near_clip, 0.05f));
                return scale * pi_cam_view.focal_pixels / depth_m;
            }
            return scale * 1.0e-3f;
        };

        struct ChildMeshScan {
            pxr::UsdGeomMesh mesh_schema;
            RawCageKey raw_cage;
            pxr::GfMatrix4d rel_gf{1.0};
            Mat4f rel_mat{};
            contract::MaterialId mat_id{};
            PtexDisplacementSpec disp{};
            std::vector<FaceBinding> bindings;
            std::uint32_t vis_mask{contract::all_ray_visibility};
            bool caster{false};
            bool receiver{false};
            Vec3f local_center{0.0f, 0.0f, 0.0f};
            Vec3f local_extents{0.0f, 0.0f, 0.0f};
            bool is_catmull_clark{false};
            bool disp_enabled{false};
            std::uint64_t n_faces{0ull};
        };
        struct ProtoTemplateScan {
            bool built{false};
            bool active{false};
            bool triangles_counted{false};
            ProtoBoundInfo bounds{};
            pxr::GfMatrix4d proto_world_inv{1.0};
            Mat4f proto_world_core{};
            std::vector<ChildMeshScan> meshes;
            std::vector<ProtoCurveRec> curves;
            std::vector<ProtoNestedPiRec> nested_pis;
        };
        std::unordered_map<std::string, ProtoTemplateScan> proto_scans;

        struct PiTier1Entry {
            RawCageKey cage;
            std::array<float, 16> rel_mat{};
            int uniform_lv{0};
            bool disp_enabled{false};
            contract::TriangleMeshDesc mesh;
        };
        std::vector<PiTier1Entry> pi_tier1_entries;
        std::unordered_map<std::uint64_t, std::vector<std::size_t>> pi_tier1_buckets;
        auto hash_pi_tier1 = [&](const RawCageKey &cage,
                                 const std::array<float, 16> &rel_mat,
                                 int uniform_lv,
                                 bool disp_enabled) noexcept -> std::uint64_t {
            std::uint64_t h = hash_raw_cage(cage);
            const auto mix = [&](std::uint64_t w) noexcept {
                h = (h ^ w) * 1099511628211ull;
            };
            mix(static_cast<std::uint64_t>(uniform_lv));
            mix(static_cast<std::uint64_t>(disp_enabled));
            for (const float v : rel_mat) {
                mix(std::bit_cast<std::uint32_t>(v));
            }
            return h;
        };

        auto resolve_pi_child_uniform_subdiv = [&](const ChildMeshScan &cm,
                                                   const pxr::GfMatrix4d &rep_world_gf) -> int {
            if (!cm.is_catmull_clark || options.flat_cage || cm.n_faces > 100000ull) {
                return 0;
            }
            if (options.subdiv_level >= 0) {
                return std::clamp(options.subdiv_level, 0, 3);
            }
            const Mat4f child_world_core = usd_transform_to_core(
                _space, mat4d_to_core_mat4f(cm.rel_gf * rep_world_gf));
            auto col_len = [&](std::size_t c) noexcept {
                const float x = child_world_core.elements[c * 4u + 0u];
                const float y = child_world_core.elements[c * 4u + 1u];
                const float z = child_world_core.elements[c * 4u + 2u];
                return std::sqrt(x * x + y * y + z * z);
            };
            const float sx = cm.local_extents.x * col_len(0u);
            const float sy = cm.local_extents.y * col_len(1u);
            const float sz = cm.local_extents.z * col_len(2u);
            const float world_diag_m = std::sqrt(sx * sx + sy * sy + sz * sz);
            const float approx_face_m =
                world_diag_m / std::sqrt(std::max(static_cast<float>(cm.n_faces), 1.0f));
            if (pi_cam_view.valid) {
                const Vec3f c_core = transform_point_mat4(child_world_core, cm.local_center);
                const float r_core = 0.5f * world_diag_m;
                const Vec3f c_cam = transform_point_mat4(pi_cam_view.world_to_camera, c_core);
                if (-c_cam.z + r_core <= 0.0f) {
                    return 0;
                }
                const float depth_m = std::max(
                    -c_cam.z - r_core, std::max(pi_cam_view.near_clip, 0.05f));
                const float face_px =
                    approx_face_m * pi_cam_view.focal_pixels / depth_m;
                if (cm.disp_enabled) {
                    if (face_px >= 6.0f && cm.n_faces <= 35000ull) return 2;
                    if (face_px >= 2.0f && cm.n_faces <= 60000ull) return 1;
                    return 0;
                }
                if (face_px >= 12.0f && cm.n_faces <= 16000ull) return 2;
                if (face_px >= 4.0f && cm.n_faces <= 60000ull) return 1;
                return 0;
            }
            if (approx_face_m >= 0.40f) {
                if (cm.disp_enabled) {
                    return (cm.n_faces <= 35000ull) ? 2 : 1;
                }
                return (cm.n_faces <= 16000ull) ? 2 : ((cm.n_faces <= 60000ull) ? 1 : 0);
            }
            if ((cm.disp_enabled || approx_face_m >= 0.12f) &&
                world_diag_m >= 0.5f && cm.n_faces <= 12000ull) {
                return 1;
            }
            return 0;
        };

        auto scan_proto = [&](const pxr::UsdPrim &proto_prim) -> ProtoTemplateScan & {
            const std::string proto_path = proto_prim.GetPath().GetString();
            auto &scan = proto_scans[proto_path];
            if (scan.built) {
                return scan;
            }
            scan.built = true;
            if (!proto_prim || !proto_prim.IsActive()) {
                return scan;
            }
            scan.active = true;
            const pxr::GfMatrix4d proto_world_gf =
                sample.world(xform_cache, proto_prim);
            double det = 0.0;
            scan.proto_world_inv = proto_world_gf.GetInverse(&det);
            scan.proto_world_core =
                usd_transform_to_core(_space, mat4d_to_core_mat4f(proto_world_gf));
            scan.bounds = get_proto_bounds(proto_prim);

            auto sub_range = pxr::UsdPrimRange(
                proto_prim, pxr::UsdTraverseInstanceProxies());
            const auto visible_child = [&](auto &sit) {
                const pxr::UsdPrim p = *sit;
                if (!p.IsActive()) {
                    sit.PruneChildren();
                    return false;
                }
                if (p != proto_prim && p.IsA<pxr::UsdGeomImageable>()) {
                    const pxr::UsdGeomImageable img(p);
                    pxr::TfToken vis_tok;
                    if (sample.attribute(img.GetVisibilityAttr(), &vis_tok) &&
                        vis_tok == pxr::UsdGeomTokens->invisible) {
                        sit.PruneChildren();
                        return false;
                    }
                }
                return purposes.accepts(sit);
            };
            // Nested instancers are recorded in this loop and expanded only
            // after it ends. Never pre-read their children in a parent's batch.
            if (parallel_proto_materials) reset_material_batch();
            for (auto sit = sub_range.begin(); sit != sub_range.end(); ++sit) {
                if (parallel_proto_materials) {
                    if (!next_material_prim(sit, sub_range, visible_child)) { break; }
                } else if (!visible_child(sit)) {
                    continue;
                }
                const pxr::UsdPrim p = *sit;
                if (p != proto_prim && p.IsA<pxr::UsdGeomPointInstancer>()) {
                    std::uint32_t c_vis = contract::all_ray_visibility;
                    bool c_caster = false;
                    bool c_recv = false;
                    resolve_inst_flags(p, c_vis, c_caster, c_recv);
                    const pxr::GfMatrix4d rel_gf =
                        sample.world(xform_cache, p) *
                        scan.proto_world_inv;
                    scan.nested_pis.push_back(ProtoNestedPiRec{
                        .prim = p,
                        .rel_gf = rel_gf,
                        .vis_mask = c_vis,
                        .caster = c_caster,
                        .receiver = c_recv});
                    sit.PruneChildren();
                    continue;
                }
                if (p.IsA<pxr::UsdGeomCurves>()) {
                    const pxr::UsdGeomCurves curves(p);
                    pxr::VtArray<int> vcounts;
                    sample.attribute(curves.GetCurveVertexCountsAttr(), &vcounts);
                    out.stats.logical_curves += vcounts.size();
                    if (!options.include_curves ||
                        (!curve_filter_tokens.empty() &&
                         !element_tokens_allow_prim(curve_filter_tokens, p))) {
                        ++out.stats.skipped_curves;
                        continue;
                    }
                    const auto resolved_mat = resolve_bound_material(p);
                    std::uint32_t c_vis = contract::all_ray_visibility;
                    bool c_caster = false;
                    bool c_recv = false;
                    resolve_inst_flags(p, c_vis, c_caster, c_recv);
                    const pxr::GfMatrix4d rel_gf =
                        sample.world(xform_cache, p) *
                        scan.proto_world_inv;
                    std::vector<contract::GeometryId> cgids;
                    if (build_curve_chunks(
                            curves, vcounts, p.GetPath().GetString(), "",
                            resolved_mat.id, resolved_mat.is_ri_surface, cgids)) {
                        if (!options.reconcile_json_path.empty()) {
                            reconcile_curve_chunks.emplace(p.GetPath().GetString(), cgids);
                        }
                        scan.curves.push_back(ProtoCurveRec{
                            .chunk_gids = std::move(cgids),
                            .rel_gf = rel_gf,
                            .vis_mask = c_vis,
                            .caster = c_caster,
                            .receiver = c_recv});
                    }
                    continue;
                }
                if (!p.IsA<pxr::UsdGeomMesh>()) {
                    continue;
                }
                const pxr::UsdGeomMesh mesh_schema(p);
                const auto resolved_mat = resolve_bound_material(
                    p, parallel_proto_materials ? prepared_mesh(p) : nullptr);
                const auto bindings = resolve_face_bindings(p, resolved_mat);
                RawCageKey raw_cage;
                if (!read_raw_cage(mesh_schema, resolved_mat.id, bindings, raw_cage)) {
                    continue;
                }
                const pxr::GfMatrix4d rel_gf =
                    sample.world(xform_cache, p) *
                    scan.proto_world_inv;
                const Mat4f rel_mat = mat4d_to_core_mat4f(rel_gf);
                std::uint32_t c_vis = contract::all_ray_visibility;
                bool c_caster = false;
                bool c_recv = false;
                resolve_inst_flags(p, c_vis, c_caster, c_recv);
                pxr::GfVec3f lmin = raw_cage.points[0];
                pxr::GfVec3f lmax = lmin;
                for (std::size_t vi = 1u; vi < raw_cage.points.size(); ++vi) {
                    const auto &pt = raw_cage.points[vi];
                    lmin[0] = std::min(lmin[0], pt[0]);
                    lmin[1] = std::min(lmin[1], pt[1]);
                    lmin[2] = std::min(lmin[2], pt[2]);
                    lmax[0] = std::max(lmax[0], pt[0]);
                    lmax[1] = std::max(lmax[1], pt[1]);
                    lmax[2] = std::max(lmax[2], pt[2]);
                }
                const Vec3f local_center{
                    0.5f * (lmin[0] + lmax[0]),
                    0.5f * (lmin[1] + lmax[1]),
                    0.5f * (lmin[2] + lmax[2])};
                const Vec3f local_extents{
                    lmax[0] - lmin[0],
                    lmax[1] - lmin[1],
                    lmax[2] - lmin[2]};
                ++out.stats.logical_meshes;
                const bool is_cc =
                    (raw_cage.subdiv_scheme == pxr::UsdGeomTokens->catmullClark);
                const std::uint64_t n_faces = raw_cage.counts.size();
                scan.meshes.push_back(ChildMeshScan{
                    .mesh_schema = mesh_schema,
                    .raw_cage = std::move(raw_cage),
                    .rel_gf = rel_gf,
                    .rel_mat = rel_mat,
                    .mat_id = resolved_mat.id,
                    .disp = resolved_mat.disp,
                    .bindings = bindings,
                    .vis_mask = c_vis,
                    .caster = c_caster,
                    .receiver = c_recv,
                    .local_center = local_center,
                    .local_extents = local_extents,
                    .is_catmull_clark = is_cc,
                    .disp_enabled =
                        (options.enable_displacement && resolved_mat.disp.enabled),
                    .n_faces = n_faces});
            }
            if (parallel_proto_materials) reset_material_batch();
            return scan;
        };

        auto prepare_proto = [&](auto &&self_prep,
                                 const pxr::UsdPrim &proto_prim,
                                 const std::optional<pxr::GfMatrix4d> &rep_world_gf) -> PreparedProto & {
            const std::string proto_path = proto_prim.GetPath().GetString();
            ProtoTemplateScan &scan = scan_proto(proto_prim);
            if (!scan.active) {
                auto &pp = prepared_protos[proto_path];
                pp.built = true;
                return pp;
            }

            std::vector<int> mesh_levels(scan.meshes.size(), 0);
            bool any_nz = false;
            for (std::size_t mi = 0u; mi < scan.meshes.size(); ++mi) {
                const auto &cm = scan.meshes[mi];
                int lv = 0;
                if (cm.is_catmull_clark && !options.flat_cage) {
                    if (options.subdiv_level >= 0) {
                        lv = std::clamp(options.subdiv_level, 0, 3);
                    } else if (cm.raw_cage.policy.uniform_level) {
                        lv = *cm.raw_cage.policy.uniform_level;
                    } else if (rep_world_gf.has_value()) {
                        lv = resolve_pi_child_uniform_subdiv(cm, *rep_world_gf);
                    }
                }
                mesh_levels[mi] = lv;
                if (lv > 0) {
                    any_nz = true;
                }
            }
            std::string proto_key = proto_path;
            if (any_nz && options.subdiv_level < 0 && !options.flat_cage) {
                proto_key += "|s=";
                for (const int lv : mesh_levels) {
                    proto_key.push_back(static_cast<char>('0' + std::clamp(lv, 0, 9)));
                }
            }
            auto &pp = prepared_protos[proto_key];
            if (pp.built) {
                return pp;
            }
            pp.built = true;
            if (scan.bounds.has_bounds) {
                pp.bound_center_local = scan.bounds.center_local;
                pp.bound_radius_local = scan.bounds.radius_local;
                pp.has_bounds = true;
            }

            struct CollectedChildMesh {
                contract::TriangleMeshDesc mesh;
                std::uint32_t vis_mask{contract::all_ray_visibility};
                bool caster{false};
                bool receiver{false};
            };
            std::vector<CollectedChildMesh> child_meshes;
            child_meshes.reserve(scan.meshes.size());
            const bool count_tris = !scan.triangles_counted;
            scan.triangles_counted = true;
            for (std::size_t mi = 0u; mi < scan.meshes.size(); ++mi) {
                const auto &cm = scan.meshes[mi];
                const int lv = mesh_levels[mi];
                contract::TriangleMeshDesc local_mesh;
                bool got_mesh = false;
                const std::uint64_t t1_hash = hash_pi_tier1(
                    cm.raw_cage, cm.rel_mat.elements, lv, cm.disp_enabled);
                auto &t1_cands = pi_tier1_buckets[t1_hash];
                for (const std::size_t ti : t1_cands) {
                    const auto &ent = pi_tier1_entries[ti];
                    if (ent.uniform_lv == lv &&
                        ent.disp_enabled == cm.disp_enabled &&
                        ent.rel_mat == cm.rel_mat.elements &&
                        raw_cage_equal(ent.cage, cm.raw_cage)) {
                        local_mesh = ent.mesh;
                        got_mesh = true;
                        break;
                    }
                }
                if (!got_mesh) {
                    if (!convert_mesh_data(
                            cm.mesh_schema, &cm.rel_mat, scan.proto_world_core,
                            cm.mat_id, cm.disp, cm.bindings, local_mesh,
                            true, nullptr, {}, std::optional<int>(lv))) {
                        continue;
                    }
                    const std::size_t ti = pi_tier1_entries.size();
                    pi_tier1_entries.push_back(PiTier1Entry{
                        .cage = cm.raw_cage,
                        .rel_mat = cm.rel_mat.elements,
                        .uniform_lv = lv,
                        .disp_enabled = cm.disp_enabled,
                        .mesh = local_mesh});
                    t1_cands.push_back(ti);
                }
                if (count_tris) {
                    out.stats.logical_triangles += local_mesh.triangles.size();
                }
                child_meshes.push_back(CollectedChildMesh{
                    .mesh = std::move(local_mesh),
                    .vis_mask = cm.vis_mask,
                    .caster = cm.caster,
                    .receiver = cm.receiver});
            }
            pp.curves = scan.curves;
            pp.nested_pis = scan.nested_pis;
            if (!child_meshes.empty() ||
                (options.pi_spatial_batch &&
                 options.pi_nested_proto_bake_max_tris > 0ull &&
                 !pp.nested_pis.empty())) {
                bool any_normals = false;
                bool any_uvs = false;
                bool any_ptex_face_id = false;
                bool any_ptex_uv = false;
                bool any_smooth = false;
                Vec3f fb_min{
                    std::numeric_limits<float>::max(),
                    std::numeric_limits<float>::max(),
                    std::numeric_limits<float>::max()};
                Vec3f fb_max{
                    -std::numeric_limits<float>::max(),
                    -std::numeric_limits<float>::max(),
                    -std::numeric_limits<float>::max()};
                for (const auto &cm : child_meshes) {
                    any_normals |= !cm.mesh.normals.values.empty();
                    any_uvs |= !cm.mesh.uv.values.empty();
                    any_ptex_face_id |= !cm.mesh.triangle_ptex_face_id.empty();
                    any_ptex_uv |= !cm.mesh.ptex_uv.values.empty();
                    any_smooth |= !cm.mesh.triangle_smooth.empty();
                }

                contract::TriangleMeshDesc merged;
                merged.name = proto_key;
                if (any_normals) {
                    merged.normals.domain = MeshAttributeDomain::corner;
                }
                if (any_uvs) {
                    merged.uv.domain = MeshAttributeDomain::corner;
                    merged.default_uv_available = true;
                }
                if (any_ptex_uv) {
                    merged.ptex_uv.domain = MeshAttributeDomain::corner;
                }
                std::map<contract::MaterialId, std::uint32_t> slot_lookup;
                std::uint32_t combined_vis = 0u;
                bool combined_caster = false;
                bool combined_recv = false;
                const auto map_child_slot = [&](MaterialId material) {
                    auto [it, added] = slot_lookup.try_emplace(
                        material, static_cast<std::uint32_t>(merged.material_slots.size()));
                    if (added) { merged.material_slots.push_back(material); }
                    return it->second;
                };
                std::vector<std::uint32_t> child_slots;
                for (const auto &cm : child_meshes) {
                    combined_vis |= cm.vis_mask;
                    combined_caster |= cm.caster;
                    combined_recv |= cm.receiver;
                    const std::uint32_t v_off =
                        static_cast<std::uint32_t>(merged.positions.size());
                    for (const auto &pos : cm.mesh.positions) {
                        fb_min.x = std::min(fb_min.x, pos.x);
                        fb_min.y = std::min(fb_min.y, pos.y);
                        fb_min.z = std::min(fb_min.z, pos.z);
                        fb_max.x = std::max(fb_max.x, pos.x);
                        fb_max.y = std::max(fb_max.y, pos.y);
                        fb_max.z = std::max(fb_max.z, pos.z);
                        merged.positions.push_back(pos);
                    }
                    const std::size_t ntris = cm.mesh.triangles.size();
                    append_corner_layers(merged, cm.mesh);
                    profile.reserve_merge(merged.triangles, ntris);
                    for (const auto &tri : cm.mesh.triangles) {
                        merged.triangles.push_back(
                            {v_off + tri[0], v_off + tri[1], v_off + tri[2]});
                    }
                    profile.reserve_merge(merged.triangle_material_slots, ntris);
                    if (cm.mesh.material_slots.size() == 1u) {
                        auto &slots = merged.triangle_material_slots;
                        slots.insert(slots.end(), ntris, map_child_slot(cm.mesh.material_slots.front()));
                    } else {
                        child_slots.clear();
                        for (const auto material : cm.mesh.material_slots) {
                            child_slots.push_back(map_child_slot(material));
                        }
                        for (const auto slot : cm.mesh.triangle_material_slots) {
                            merged.triangle_material_slots.push_back(child_slots[slot]);
                        }
                    }
                    if (any_smooth) {
                        if (cm.mesh.triangle_smooth.size() == ntris) {
                            merged.triangle_smooth.insert(
                                merged.triangle_smooth.end(),
                                cm.mesh.triangle_smooth.begin(),
                                cm.mesh.triangle_smooth.end());
                        } else {
                            merged.triangle_smooth.insert(
                                merged.triangle_smooth.end(), ntris, 0u);
                        }
                    }
                    if (!cm.mesh.triangle_ptex_face_data.empty()) {
                        merged.triangle_ptex_face_data.insert(
                            merged.triangle_ptex_face_data.end(),
                            cm.mesh.triangle_ptex_face_data.begin(),
                            cm.mesh.triangle_ptex_face_data.end());
                    } else if (any_ptex_face_id) {
                        merged.triangle_ptex_face_data.insert(
                            merged.triangle_ptex_face_data.end(), ntris, 0u);
                    }
                    if (any_ptex_face_id) {
                        if (cm.mesh.triangle_ptex_face_id.size() == ntris) {
                            merged.triangle_ptex_face_id.insert(
                                merged.triangle_ptex_face_id.end(),
                                cm.mesh.triangle_ptex_face_id.begin(),
                                cm.mesh.triangle_ptex_face_id.end());
                        } else {
                            merged.triangle_ptex_face_id.insert(
                                merged.triangle_ptex_face_id.end(), ntris, 0u);
                        }
                    }
                    if (any_ptex_uv) {
                        if (cm.mesh.ptex_uv.values.size() == ntris * 3u) {
                            merged.ptex_uv.values.insert(
                                merged.ptex_uv.values.end(),
                                cm.mesh.ptex_uv.values.begin(),
                                cm.mesh.ptex_uv.values.end());
                        } else {
                            merged.ptex_uv.values.insert(
                                merged.ptex_uv.values.end(), ntris * 3u, Vec2f{0.0f, 0.0f});
                        }
                    }
                    if (any_uvs) {
                        if (cm.mesh.uv.values.size() == ntris * 3u) {
                            merged.uv.values.insert(
                                merged.uv.values.end(),
                                cm.mesh.uv.values.begin(),
                                cm.mesh.uv.values.end());
                        } else {
                            merged.uv.values.insert(
                                merged.uv.values.end(), ntris * 3u, Vec2f{0.0f, 0.0f});
                        }
                    }
                    if (any_normals) {
                        if (cm.mesh.normals.values.size() == ntris * 3u) {
                            merged.normals.values.insert(
                                merged.normals.values.end(),
                                cm.mesh.normals.values.begin(),
                                cm.mesh.normals.values.end());
                        } else {
                            for (const auto &tri : cm.mesh.triangles) {
                                const Vec3f &p0 = cm.mesh.positions[tri[0]];
                                const Vec3f &p1 = cm.mesh.positions[tri[1]];
                                const Vec3f &p2 = cm.mesh.positions[tri[2]];
                                const Vec3f fn = compute_flat_tri_normal(p0, p1, p2);
                                merged.normals.values.push_back(fn);
                                merged.normals.values.push_back(fn);
                                merged.normals.values.push_back(fn);
                            }
                        }
                    }
                }

                if (options.pi_spatial_batch &&
                    options.pi_nested_proto_bake_max_tris > 0ull &&
                    !pp.nested_pis.empty()) {
                    std::vector<ProtoNestedPiRec> remaining_nested;
                    for (const auto &np : pp.nested_pis) {
                        const pxr::UsdGeomPointInstancer np_pi(np.prim);
                        const pxr::UsdTimeCode np_tc = sample.instancer_time(np_pi);
                        pxr::VtArray<int> np_indices;
                        pxr::SdfPathVector np_proto_paths;
                        if (!sample.attribute(np_pi.GetProtoIndicesAttr(), &np_indices) ||
                            np_indices.empty() ||
                            !np_pi.GetPrototypesRel().GetTargets(&np_proto_paths) ||
                            np_proto_paths.empty()) {
                            continue;
                        }
                        const std::vector<bool> np_mask = np_pi.ComputeMaskAtTime(np_tc);
                        if (!np_mask.empty()) {
                            pxr::UsdGeomPointInstancer::ApplyMaskToArray(
                                np_mask, &np_indices);
                        }
                        if (np_indices.empty()) {
                            continue;
                        }
                        pxr::VtArray<pxr::GfMatrix4d> np_xforms;
                        const bool np_xf_ok = np_pi.ComputeInstanceTransformsAtTime(
                            &np_xforms,
                            np_tc,
                            np_tc,
                            pxr::UsdGeomPointInstancer::IncludeProtoXform,
                            pxr::UsdGeomPointInstancer::ApplyMask);
                        if (!np_xf_ok || np_xforms.size() != np_indices.size()) {
                            remaining_nested.push_back(np);
                            continue;
                        }

                        std::vector<PreparedProto *> sub_protos(np_proto_paths.size(), nullptr);
                        std::vector<std::optional<pxr::GfMatrix4d>> sub_rep_w(np_proto_paths.size());
                        if (rep_world_gf.has_value() &&
                            options.subdiv_level < 0 && !options.flat_cage) {
                            const pxr::GfMatrix4d np_base_gf = np.rel_gf * *rep_world_gf;
                            std::vector<ProtoBoundInfo> sb(np_proto_paths.size());
                            for (std::size_t sp = 0u; sp < np_proto_paths.size(); ++sp) {
                                sb[sp] = get_proto_bounds(stage->GetPrimAtPath(np_proto_paths[sp]));
                            }
                            std::vector<float> best_m(np_proto_paths.size(), -1.0f);
                            for (std::size_t ni = 0u; ni < np_indices.size(); ++ni) {
                                const int spidx = np_indices[ni];
                                if (spidx < 0 || static_cast<std::size_t>(spidx) >= np_proto_paths.size()) {
                                    continue;
                                }
                                const std::size_t sp = static_cast<std::size_t>(spidx);
                                const pxr::GfMatrix4d w = np_xforms[ni] * np_base_gf;
                                const float m = placement_lod_metric(w, sb[sp]);
                                if (!sub_rep_w[sp] || m > best_m[sp]) {
                                    best_m[sp] = m;
                                    sub_rep_w[sp] = w;
                                }
                            }
                        }
                        for (std::size_t sp = 0u; sp < np_proto_paths.size(); ++sp) {
                            sub_protos[sp] = &self_prep(
                                self_prep,
                                stage->GetPrimAtPath(np_proto_paths[sp]),
                                sub_rep_w[sp]);
                        }

                        bool eligible = true;
                        std::string ineligible_reason;
                        struct NestedValidEntry {
                            std::size_t ni{};
                            std::uint32_t eff_vis{};
                            bool eff_caster{};
                            bool eff_recv{};
                            std::uint64_t tris{};
                        };
                        std::vector<NestedValidEntry> valid_entries;
                        std::uint64_t total_valid_tris = 0ull;

                        for (std::size_t ni = 0u; ni < np_indices.size(); ++ni) {
                            const int spidx = np_indices[ni];
                            if (spidx < 0 ||
                                static_cast<std::size_t>(spidx) >= sub_protos.size()) {
                                continue;
                            }
                            const PreparedProto *spp =
                                sub_protos[static_cast<std::size_t>(spidx)];
                            if (spp == nullptr ||
                                (!spp->has_mesh && spp->extra_meshes.empty() &&
                                 spp->curves.empty() && spp->nested_pis.empty())) {
                                continue;
                            }
                            if (!spp->curves.empty() || !spp->nested_pis.empty() ||
                                !spp->extra_meshes.empty() || !spp->has_mesh ||
                                !spp->merged_mesh.has_value()) {
                                eligible = false;
                                if (!spp->curves.empty()) {
                                    ineligible_reason = "contains_curves";
                                } else if (!spp->nested_pis.empty()) {
                                    ineligible_reason = "contains_unbaked_nested_pi";
                                } else if (!spp->extra_meshes.empty()) {
                                    ineligible_reason = "contains_extra_meshes";
                                } else {
                                    ineligible_reason = "missing_mesh";
                                }
                                break;
                            }
                            const std::uint32_t eff_vis = np.vis_mask & spp->mesh_vis_mask;
                            const bool eff_caster = np.caster || spp->mesh_caster;
                            const bool eff_recv = np.receiver || spp->mesh_receiver;
                            const std::uint64_t sub_tris =
                                spp->merged_mesh->triangles.size();
                            total_valid_tris += sub_tris;
                            if (!options.pi_nested_fit_budget &&
                                total_valid_tris > options.pi_nested_proto_bake_max_tris) {
                                eligible = false;
                                ineligible_reason = "exceeds_nested_bake_max_tris";
                                break;
                            }
                            valid_entries.push_back(NestedValidEntry{
                                .ni = ni,
                                .eff_vis = eff_vis,
                                .eff_caster = eff_caster,
                                .eff_recv = eff_recv,
                                .tris = sub_tris});
                        }

                        std::uint64_t added_tris = 0ull;
                        std::uint64_t baked_insts = 0ull;
                        double scale_comp = 1.0;
                        using NestedFlagKey = std::tuple<std::uint32_t, bool, bool>;
                        std::map<NestedFlagKey, std::vector<std::size_t>> flag_groups;

                        if (eligible && !valid_entries.empty()) {
                            if (total_valid_tris > options.pi_nested_proto_bake_max_tris &&
                                options.pi_nested_fit_budget) {
                                const double avg_tris = std::max(
                                    1.0,
                                    static_cast<double>(total_valid_tris) /
                                        static_cast<double>(valid_entries.size()));
                                const std::size_t keep_count = std::clamp<std::size_t>(
                                    static_cast<std::size_t>(
                                        static_cast<double>(options.pi_nested_proto_bake_max_tris) /
                                        avg_tris),
                                    std::size_t{1u}, valid_entries.size());
                                scale_comp = std::clamp(
                                    std::sqrt(static_cast<double>(valid_entries.size()) /
                                              static_cast<double>(keep_count)),
                                    1.0, 2.4);
                                for (std::size_t k = 0u; k < keep_count; ++k) {
                                    const std::size_t sel_idx =
                                        (k * valid_entries.size()) / keep_count;
                                    const auto &e = valid_entries[sel_idx];
                                    added_tris += e.tris;
                                    ++baked_insts;
                                    flag_groups[NestedFlagKey{e.eff_vis, e.eff_caster, e.eff_recv}]
                                        .push_back(e.ni);
                                }
                                out.stats.geometry_substitutions += valid_entries.size();
                                std::cout << "[PI] APPROX nested-PI budget-fit "
                                          << np.prim.GetPath().GetString()
                                          << " (kept=" << baked_insts << "/"
                                          << valid_entries.size()
                                          << ", tris=" << added_tris << "/"
                                          << total_valid_tris
                                          << ", scale_comp=" << scale_comp
                                          << ") into proto " << proto_key << '\n';
                            } else {
                                for (const auto &e : valid_entries) {
                                    added_tris += e.tris;
                                    ++baked_insts;
                                    flag_groups[NestedFlagKey{e.eff_vis, e.eff_caster, e.eff_recv}]
                                        .push_back(e.ni);
                                }
                            }
                        }

                        if (!eligible) {
                            std::cout << "[PI] Unbaked nested PI " << np.prim.GetPath().GetString()
                                      << " (reason=" << ineligible_reason
                                      << ", added_tris=" << total_valid_tris
                                      << ") in proto " << proto_key << '\n';
                            remaining_nested.push_back(np);
                            continue;
                        }
                        if (baked_insts == 0u || added_tris == 0u) {
                            continue;
                        }

                        pxr::GfMatrix4d local_scale_xf(1.0);
                        if (scale_comp > 1.0001) {
                            local_scale_xf.SetScale(
                                pxr::GfVec3d(scale_comp, scale_comp, scale_comp));
                        }
                        bool merged_directly = false;
                        if (flag_groups.size() == 1u) {
                            const auto &[g_vis, g_caster, g_recv] =
                                flag_groups.begin()->first;
                            const bool compat_flags =
                                merged.triangles.empty() ||
                                (g_vis == combined_vis &&
                                 g_caster == combined_caster &&
                                 g_recv == combined_recv);
                            if (compat_flags &&
                                (merged.triangles.size() + added_tris) <=
                                    options.pi_nested_proto_bake_max_tris &&
                                (merged.triangles.size() + added_tris) <=
                                    kMaxSingleMeshTris) {
                                if (merged.triangles.empty()) {
                                    combined_vis = g_vis;
                                    combined_caster = g_caster;
                                    combined_recv = g_recv;
                                }
                                for (const std::size_t ni : flag_groups.begin()->second) {
                                    const int spidx = np_indices[ni];
                                    const PreparedProto *spp =
                                        sub_protos[static_cast<std::size_t>(spidx)];
                                    const pxr::GfMatrix4d nested_rel_gf =
                                        (scale_comp > 1.0001)
                                            ? (local_scale_xf * np_xforms[ni] * np.rel_gf)
                                            : (np_xforms[ni] * np.rel_gf);
                                    const Mat4f xf = mat4d_to_core_mat4f(nested_rel_gf);
                                    append_transformed_mesh(
                                        *spp->merged_mesh, xf, merged, slot_lookup,
                                        &fb_min, &fb_max);
                                }
                                merged_directly = true;
                                std::cout << "[PI] Baked nested PI "
                                          << np.prim.GetPath().GetString()
                                          << " (instances=" << baked_insts
                                          << ", tris=" << added_tris
                                          << ", target=merged) into proto "
                                          << proto_key << '\n';
                            }
                        }

                        if (!merged_directly) {
                            constexpr std::uint64_t kExtraChunkMaxTris = 1'000'000ull;
                            std::size_t total_chunks_emitted = 0u;
                            for (const auto &[fkey, indices] : flag_groups) {
                                const auto [g_vis, g_caster, g_recv] = fkey;
                                contract::TriangleMeshDesc chunk;
                                std::map<contract::MaterialId, std::uint32_t> chunk_slots;
                                auto flush_chunk = [&]() {
                                    if (chunk.triangles.empty()) {
                                        return;
                                    }
                                    chunk.name = proto_key + "#nested_" +
                                                 std::to_string(pp.extra_meshes.size());
                                    if (!chunk.uv.values.empty()) {
                                        chunk.uv.domain = MeshAttributeDomain::corner;
                                        chunk.default_uv_available = true;
                                        chunk.uv_layers["st"] = chunk.uv;
                                    }
                                    pp.extra_meshes.push_back(ProtoExtraMesh{
                                        .mesh = std::move(chunk),
                                        .gid = std::nullopt,
                                        .vis_mask = g_vis,
                                        .caster = g_caster,
                                        .receiver = g_recv});
                                    chunk = contract::TriangleMeshDesc{};
                                    chunk_slots.clear();
                                    ++total_chunks_emitted;
                                };
                                for (const std::size_t ni : indices) {
                                    const int spidx = np_indices[ni];
                                    const PreparedProto *spp =
                                        sub_protos[static_cast<std::size_t>(spidx)];
                                    const std::uint64_t mtris =
                                        spp->merged_mesh->triangles.size();
                                    if (!chunk.triangles.empty() &&
                                        (chunk.triangles.size() + mtris) >
                                            kExtraChunkMaxTris) {
                                        flush_chunk();
                                    }
                                    const pxr::GfMatrix4d nested_rel_gf =
                                        (scale_comp > 1.0001)
                                            ? (local_scale_xf * np_xforms[ni] * np.rel_gf)
                                            : (np_xforms[ni] * np.rel_gf);
                                    const Mat4f xf = mat4d_to_core_mat4f(nested_rel_gf);
                                    append_transformed_mesh(
                                        *spp->merged_mesh, xf, chunk, chunk_slots,
                                        &fb_min, &fb_max);
                                }
                                flush_chunk();
                            }
                            std::cout << "[PI] Baked nested PI "
                                      << np.prim.GetPath().GetString()
                                      << " (instances=" << baked_insts
                                      << ", tris=" << added_tris
                                      << ", target=extra_chunks="
                                      << total_chunks_emitted
                                      << ") into proto " << proto_key << '\n';
                        }
                    }
                    pp.nested_pis = std::move(remaining_nested);
                }

                if (!merged.uv.values.empty()) {
                    merged.uv.domain = MeshAttributeDomain::corner;
                    merged.default_uv_available = true;
                    merged.uv_layers["st"] = merged.uv;
                }
                pp.mesh_vis_mask =
                    !merged.triangles.empty() ? combined_vis : contract::all_ray_visibility;
                pp.mesh_caster = combined_caster;
                pp.mesh_receiver = combined_recv;
                if (!merged.triangles.empty()) {
                    bool all_mats_eligible = !merged.material_slots.empty();
                    for (const auto mid : merged.material_slots) {
                        const auto mit = material_partition_eligible.find(mid.value);
                        if (mit == material_partition_eligible.end() || !mit->second) {
                            all_mats_eligible = false;
                            break;
                        }
                    }
                    pp.has_mesh = true;
                    pp.has_local_aabb = (fb_min.x <= fb_max.x);
                    if (pp.has_local_aabb) {
                        pp.local_bmin = fb_min;
                        pp.local_bmax = fb_max;
                    }
                    pp.partition_eligible =
                        pp.extra_meshes.empty() && pp.curves.empty() &&
                        !pp.mesh_caster &&
                        pp.has_local_aabb && all_mats_eligible;
                    pp.merged_mesh = std::move(merged);
                }
                if (fb_min.x <= fb_max.x) {
                    if (pp.has_bounds) {
                        const Vec3f prev_min{
                            pp.bound_center_local.x - pp.bound_radius_local,
                            pp.bound_center_local.y - pp.bound_radius_local,
                            pp.bound_center_local.z - pp.bound_radius_local};
                        const Vec3f prev_max{
                            pp.bound_center_local.x + pp.bound_radius_local,
                            pp.bound_center_local.y + pp.bound_radius_local,
                            pp.bound_center_local.z + pp.bound_radius_local};
                        fb_min.x = std::min(fb_min.x, prev_min.x);
                        fb_min.y = std::min(fb_min.y, prev_min.y);
                        fb_min.z = std::min(fb_min.z, prev_min.z);
                        fb_max.x = std::max(fb_max.x, prev_max.x);
                        fb_max.y = std::max(fb_max.y, prev_max.y);
                        fb_max.z = std::max(fb_max.z, prev_max.z);
                    }
                    pp.bound_center_local = Vec3f{
                        0.5f * (fb_min.x + fb_max.x),
                        0.5f * (fb_min.y + fb_max.y),
                        0.5f * (fb_min.z + fb_max.z)};
                    const Vec3f he{
                        0.5f * (fb_max.x - fb_min.x),
                        0.5f * (fb_max.y - fb_min.y),
                        0.5f * (fb_max.z - fb_min.z)};
                    pp.bound_radius_local = std::sqrt(
                        he.x * he.x + he.y * he.y + he.z * he.z);
                    pp.has_bounds = true;
                }
            }
            return pp;
        };

        // Collection membership on a PointInstancer applies to its placements.
        std::uint32_t placement_group{};
        struct StagedPiInstance {
            std::uint32_t light_group{};
            contract::GeometryId gid{};
            Mat4f transform{};
            std::uint32_t visibility_mask{contract::all_ray_visibility};
            bool is_caustics_caster{false};
            bool is_caustics_receiver{false};
        };
        std::vector<StagedPiInstance> staged_pi_instances;
        std::uint64_t total_pi_emitted = 0ull;
        std::uint64_t total_pi_culled = 0ull;
        const std::uint64_t base_static_instances = out.stats.emitted_instances;

        struct PartTemplateMeta {
            std::uint32_t light_group{};
            contract::GeometryId gid{};
            Vec3f local_bmin{};
            Vec3f local_bmax{};
            Vec3f local_center{};
            bool caster{false};
            bool receiver{false};
            Mat4f first_transform{};
        };
        auto part_set = std::make_shared<contract::InstancedPartitionSet>();
        std::vector<PartTemplateMeta> part_template_metas;
        using PartTemplateKey = std::tuple<std::uint64_t, std::uint32_t, std::uint32_t, bool>;
        std::map<PartTemplateKey, std::uint32_t> part_template_lookup;
        std::vector<std::vector<contract::PartitionedInstanceRecord>> part_chunks;
        std::uint64_t total_partitioned_count = 0ull;
        constexpr std::size_t kPartChunkCapacity = 1'048'576u;
        const bool parallel_pi = profile.fast && UsdLoadProfile::enabled("PSYCLES_USD_PARALLEL_PI");
        std::uint64_t parallel_pi_records = 0, parallel_pi_groups = 0;

        auto partition_template = [&](contract::GeometryId gid, const Mat4f &xf_core,
                                      std::uint32_t vis_mask, bool receiver,
                                      const Vec3f &local_bmin, const Vec3f &local_bmax) {
            const PartTemplateKey key{gid.value, vis_mask, placement_group, receiver};
            std::uint32_t tpl_idx = 0u;
            if (const auto tit = part_template_lookup.find(key);
                tit != part_template_lookup.end()) {
                tpl_idx = tit->second;
            } else {
                tpl_idx = static_cast<std::uint32_t>(part_set->templates.size());
                part_template_lookup.emplace(key, tpl_idx);
                const contract::InstanceId tpl_iid{_next_id++};
                part_set->templates.push_back(contract::PartitionedInstanceTemplate{
                    .template_instance_id = tpl_iid,
                    .geometry = gid,
                    .ray_visibility = vis_mask});
                part_template_metas.push_back(PartTemplateMeta{
                    .light_group = placement_group,
                    .gid = gid,
                    .local_bmin = local_bmin,
                    .local_bmax = local_bmax,
                    .local_center = {
                        0.5f * (local_bmin.x + local_bmax.x),
                        0.5f * (local_bmin.y + local_bmax.y),
                        0.5f * (local_bmin.z + local_bmax.z)},
                    .caster = false,
                    .receiver = receiver,
                    .first_transform = xf_core});
            }
            return tpl_idx;
        };
        auto writable_chunk = [&]() -> std::vector<contract::PartitionedInstanceRecord> & {
            if (part_chunks.empty() ||
                part_chunks.back().size() >= kPartChunkCapacity) {
                part_chunks.emplace_back();
                part_chunks.back().reserve(
                    profile.fast ? kPartChunkCapacity
                                 : std::min<std::size_t>(kPartChunkCapacity, 262'144u));
                if (profile.active) {
                    ++profile.pi_chunk_reserves;
                    profile.pi_chunk_reserved_records += part_chunks.back().capacity();
                }
            }
            return part_chunks.back();
        };
        const auto partition_record = [](const Mat4f &xf_core, std::uint32_t tpl_idx, std::uint64_t index) {
            const auto &e = xf_core.elements;
            return contract::PartitionedInstanceRecord{
                .transform_3x4 = {
                    e[0u], e[4u], e[8u],  e[12u],
                    e[1u], e[5u], e[9u],  e[13u],
                    e[2u], e[6u], e[10u], e[14u]},
                .template_index = tpl_idx,
                .global_id = static_cast<std::uint32_t>(index)};
        };
        auto stage_partitioned_instance = [&](contract::GeometryId gid, const Mat4f &xf_core,
                                              std::uint32_t vis_mask, bool receiver,
                                              const Vec3f &local_bmin, const Vec3f &local_bmax,
                                              std::uint64_t &local_emitted) {
            const auto tpl_idx = partition_template(gid, xf_core, vis_mask, receiver, local_bmin, local_bmax);
            writable_chunk().push_back(partition_record(xf_core, tpl_idx, total_partitioned_count));
            ++total_partitioned_count;
            ++local_emitted;
        };

        auto stage_or_count_instance = [&](contract::GeometryId gid,
                                           const Mat4f &xf_core,
                                           std::uint32_t vis_mask,
                                           bool caster,
                                           bool receiver,
                                           std::uint64_t &local_emitted) {
            ++total_pi_emitted;
            ++local_emitted;
            staged_pi_instances.push_back(StagedPiInstance{
                .light_group = placement_group,
                .gid = gid,
                .transform = xf_core,
                .visibility_mask = vis_mask,
                .is_caustics_caster = caster,
                .is_caustics_receiver = receiver});
        };

        auto max_core_axis_scale = [](const Mat4f &m) noexcept {
            const float sx = std::sqrt(
                m.elements[0] * m.elements[0] +
                m.elements[1] * m.elements[1] +
                m.elements[2] * m.elements[2]);
            const float sy = std::sqrt(
                m.elements[4] * m.elements[4] +
                m.elements[5] * m.elements[5] +
                m.elements[6] * m.elements[6]);
            const float sz = std::sqrt(
                m.elements[8] * m.elements[8] +
                m.elements[9] * m.elements[9] +
                m.elements[10] * m.elements[10]);
            return std::max({sx, sy, sz});
        };

        struct PiExpandStats {
            std::uint64_t emitted{0ull};
            std::uint64_t masked{0ull};
            std::uint64_t culled{0ull};
            std::size_t protos{0u};
            int max_depth{0};
        };

        auto publish_prototype = [&](const contract::TriangleMeshDesc &mesh,
                                     bool can_share) -> contract::GeometryId {
            const contract::GeometryId gid{_next_id++};
            // Partition templates are keyed by (geometry, visibility).
            // Retain that identity even when two payloads compare equal.
            if (can_share && options.share_identical_meshes) {
                if (auto found = static_meshes.find_or_record(delta, mesh)) {
                    _geometry_ids.try_emplace(mesh.name, *found);
                    return *found;
                }
            }
            out.stats.emitted_triangles += mesh.triangles.size();
            delta.emplace<contract::UpsertGeometry>(gid, mesh);
            _geometry_ids.try_emplace(mesh.name, gid);
            ++out.stats.emitted_geometries;
            return gid;
        };

        auto ensure_proto_mesh_gid = [&](PreparedProto &pp) -> contract::GeometryId {
            if (pp.mesh_gid.has_value()) {
                return *pp.mesh_gid;
            }
            if (!pp.merged_mesh.has_value() || pp.merged_mesh->triangles.empty()) {
                return contract::GeometryId{};
            }
            pp.mesh_gid = publish_prototype(
                *pp.merged_mesh,
                !pp.partition_eligible || !options.lossless_pi_partition);
            return *pp.mesh_gid;
        };

        auto ensure_extra_mesh_gid = [&](ProtoExtraMesh &em) -> contract::GeometryId {
            if (em.gid.has_value()) {
                return *em.gid;
            }
            if (em.mesh.triangles.empty()) {
                return contract::GeometryId{};
            }
            em.gid = publish_prototype(em.mesh, true);
            return *em.gid;
        };

        struct ParsedPiCacheEntry {
            bool valid{false};
            std::string pi_path;
            std::uint64_t raw_count{};
            std::uint64_t masked_count{};
            pxr::VtArray<int> proto_indices;
            std::vector<std::int64_t> active_ids;
            pxr::VtArray<pxr::GfMatrix4d> xforms;
            pxr::SdfPathVector proto_paths;
        };
        std::unordered_map<std::string, ParsedPiCacheEntry> nested_pi_cache;

        struct PiReconcileState {
            std::string path;
            std::uint64_t raw_instances{};
            std::uint64_t authored_masked{};
            std::uint64_t active_depth0{};
            std::uint64_t nested_active{};
            std::uint64_t draw_items{};
            std::uint64_t renderer_culled{};
            std::uint64_t renderer_capped{};
            std::uint64_t skipped_empty_proto{};
            std::uint64_t skipped_invalid_proto_index{};
            std::uint64_t geometry_substitutions{};
            ReconcileChecksum128 depth0_hash;
            ReconcileChecksum128 nested_hash;
            bool logged_bad_proto{false};
        };

        auto parse_pi_entry = [&](const pxr::UsdPrim &pi_prim,
                                  ParsedPiCacheEntry &dst,
                                  PiReconcileState &rec,
                                  int depth) -> bool {
            dst.pi_path = pi_prim.GetPath().GetString();
            const pxr::UsdGeomPointInstancer pi(pi_prim);
            const pxr::UsdTimeCode pi_tc = sample.instancer_time(pi);
            pxr::VtArray<int> proto_indices;
            if (!sample.attribute(pi.GetProtoIndicesAttr(), &proto_indices) ||
                proto_indices.empty()) {
                pxr::VtArray<pxr::GfVec3f> fallback_pos;
                sample.attribute(pi.GetPositionsAttr(), &fallback_pos);
                if (!fallback_pos.empty()) {
                    rec.skipped_invalid_proto_index += fallback_pos.size();
                    out.stats.skipped_invalid_proto_index_instances += fallback_pos.size();
                    if (!rec.logged_bad_proto) {
                        rec.logged_bad_proto = true;
                        std::cout << "[PI] ERROR empty protoIndices with positions="
                                  << fallback_pos.size() << " at " << dst.pi_path << '\n';
                    }
                }
                return false;
            }
            pxr::SdfPathVector proto_paths;
            if (!pi.GetPrototypesRel().GetTargets(&proto_paths) ||
                proto_paths.empty()) {
                rec.skipped_invalid_proto_index += proto_indices.size();
                out.stats.skipped_invalid_proto_index_instances += proto_indices.size();
                if (!rec.logged_bad_proto) {
                    rec.logged_bad_proto = true;
                    std::cout << "[PI] ERROR empty prototypes rel at " << dst.pi_path << '\n';
                }
                return false;
            }

            dst.raw_count = proto_indices.size();
            pxr::VtArray<std::int64_t> raw_ids;
            const bool has_ids =
                sample.attribute(pi.GetIdsAttr(), &raw_ids) &&
                raw_ids.size() == proto_indices.size();
            std::vector<std::int64_t> active_ids(proto_indices.size());
            for (std::size_t idx = 0u; idx < proto_indices.size(); ++idx) {
                active_ids[idx] = has_ids ? raw_ids[idx] : static_cast<std::int64_t>(idx);
            }

            const std::vector<bool> mask = pi.ComputeMaskAtTime(pi_tc);
            if (!mask.empty() && mask.size() == proto_indices.size()) {
                std::size_t write_idx = 0u;
                for (std::size_t idx = 0u; idx < proto_indices.size(); ++idx) {
                    if (mask[idx]) {
                        proto_indices[write_idx] = proto_indices[idx];
                        active_ids[write_idx] = active_ids[idx];
                        ++write_idx;
                    }
                }
                proto_indices.resize(write_idx);
                active_ids.resize(write_idx);
            }
            dst.masked_count = dst.raw_count - proto_indices.size();
            if (proto_indices.empty()) {
                // A fully authored mask is a valid, empty group. Still count
                // its raw and masked placements before skipping expansion.
                dst.valid = true;
                return true;
            }

            pxr::VtArray<pxr::GfMatrix4d> xforms;
            const bool xf_ok = [&] {
                const auto transform_timer = profile.measure(profile.transforms);
                return pi.ComputeInstanceTransformsAtTime(
                    &xforms,
                    pi_tc,
                    pi_tc,
                    pxr::UsdGeomPointInstancer::IncludeProtoXform,
                    pxr::UsdGeomPointInstancer::ApplyMask);
            }();
            if (!xf_ok || xforms.size() != proto_indices.size()) {
                const std::string msg =
                    "[PI] Transform/protoIndices mismatch at " +
                    dst.pi_path + " (xforms=" +
                    std::to_string(xforms.size()) + ", masked_protoIndices=" +
                    std::to_string(proto_indices.size()) + ")";
                std::cout << msg << '\n';
                out.diagnostics.push_back(msg);
                rec.skipped_invalid_proto_index += proto_indices.size();
                out.stats.skipped_invalid_proto_index_instances += proto_indices.size();
                return false;
            }

            dst.proto_indices = std::move(proto_indices);
            dst.active_ids = std::move(active_ids);
            dst.xforms = std::move(xforms);
            dst.proto_paths = std::move(proto_paths);
            dst.valid = true;
            (void)depth;
            (void)rec;
            return true;
        };

        auto expand_pi = [&](auto &&self,
                             const pxr::UsdPrim &pi_prim,
                             const pxr::GfMatrix4d &pi_world_gf,
                             std::uint32_t parent_vis_mask,
                             bool parent_caster,
                             bool parent_receiver,
                             int depth,
                             std::uint64_t parent_multiplier,
                             PiExpandStats &stats_out,
                             PiReconcileState &rec,
                             std::size_t id_prefix_len) -> void {
            if (depth > 4) {
                std::cout << "[PI] Skipping nested PointInstancer exceeding depth 4 at "
                          << pi_prim.GetPath().GetString() << '\n';
                return;
            }
            stats_out.max_depth = std::max(stats_out.max_depth, depth);

            ParsedPiCacheEntry local_entry;
            ParsedPiCacheEntry *entry_ptr = &local_entry;
            if (depth > 0) {
                const std::string cache_key = pi_prim.GetPath().GetString();
                auto [cit, cinserted] = nested_pi_cache.try_emplace(cache_key);
                if (cinserted) {
                    parse_pi_entry(pi_prim, cit->second, rec, depth);
                }
                entry_ptr = &cit->second;
            } else {
                parse_pi_entry(pi_prim, local_entry, rec, depth);
            }
            const ParsedPiCacheEntry &entry = *entry_ptr;
            if (!entry.valid) {
                return;
            }

            if (depth == 0) {
                rec.raw_instances += entry.raw_count;
                stats_out.protos = entry.proto_paths.size();
            }
            rec.authored_masked += entry.masked_count;
            out.stats.authored_masked_pi_instances += entry.masked_count;
            stats_out.masked += entry.masked_count;

            if (entry.proto_indices.empty()) {
                return;
            }

            const auto &proto_indices = entry.proto_indices;
            const auto &active_ids = entry.active_ids;
            const auto &xforms = entry.xforms;
            const std::size_t n_protos = entry.proto_paths.size();
            std::vector<bool> proto_used(n_protos, false);
            for (const int pidx : proto_indices) {
                if (pidx >= 0 && static_cast<std::size_t>(pidx) < n_protos) {
                    proto_used[static_cast<std::size_t>(pidx)] = true;
                }
            }
            const bool compute_pi_lod = (options.subdiv_level < 0 && !options.flat_cage);
            std::vector<std::optional<std::size_t>> best_occ(n_protos);
            if (compute_pi_lod) {
                std::vector<ProtoBoundInfo> bounds_by_p(n_protos);
                for (std::size_t p = 0u; p < n_protos; ++p) {
                    if (proto_used[p]) {
                        bounds_by_p[p] = get_proto_bounds(stage->GetPrimAtPath(entry.proto_paths[p]));
                    }
                }
                std::vector<float> best_metric(n_protos, -1.0f);
                for (std::size_t i = 0u; i < proto_indices.size(); ++i) {
                    const int pidx = proto_indices[i];
                    if (pidx < 0 || static_cast<std::size_t>(pidx) >= n_protos) {
                        continue;
                    }
                    const std::size_t p = static_cast<std::size_t>(pidx);
                    const float m = placement_lod_metric(xforms[i] * pi_world_gf, bounds_by_p[p]);
                    if (!best_occ[p] || m > best_metric[p]) {
                        best_metric[p] = m;
                        best_occ[p] = i;
                    }
                }
            }
            std::vector<PreparedProto *> protos_resolved(n_protos, nullptr);
            for (std::size_t p = 0u; p < n_protos; ++p) {
                if (!proto_used[p]) {
                    continue;
                }
                const pxr::UsdPrim p_prim = stage->GetPrimAtPath(entry.proto_paths[p]);
                std::optional<pxr::GfMatrix4d> rep_world_gf;
                if (compute_pi_lod && best_occ[p].has_value()) {
                    rep_world_gf = xforms[*best_occ[p]] * pi_world_gf;
                }
                protos_resolved[p] = &prepare_proto(prepare_proto, p_prim, rep_world_gf);
            }
            const std::string &pi_path = entry.pi_path;
            const bool level_partition_eligible =
                options.lossless_pi_partition && !options.pi_spatial_batch &&
                (parent_multiplier * static_cast<std::uint64_t>(proto_indices.size()) >=
                 options.pi_partition_threshold);

            std::vector<std::uint64_t> proto_occ_counts(protos_resolved.size(), 0ull);
            // A partition-only leaf has exactly one output record per active
            // placement. Collect first occurrences *in authored order* so
            // geometry and template IDs are still issued serially, even if
            // multiple indices resolve to the same mesh. Mixed or invalid
            // entries keep the general emitter and its diagnostics.
            bool leaf = parallel_pi && level_partition_eligible && !pi_culler.enabled &&
                        !parent_caster && !options.pi_max_instances_per_pi &&
                        proto_indices.size() >= 8192u && active_ids.size() == proto_indices.size();
            std::vector<std::size_t> first_occurrences;
            for (std::size_t i = 0; i < proto_indices.size(); ++i) {
                const int raw_pidx = proto_indices[i];
                if (raw_pidx >= 0 &&
                    static_cast<std::size_t>(raw_pidx) < proto_occ_counts.size()) {
                    const auto p = static_cast<std::size_t>(raw_pidx);
                    if (++proto_occ_counts[p] == 1 && leaf) {
                        const auto *pp = protos_resolved[p];
                        leaf = pp && pp->has_mesh && pp->partition_eligible &&
                               pp->extra_meshes.empty() && pp->curves.empty() && pp->nested_pis.empty() &&
                               (pp->mesh_gid ? pp->mesh_gid->value != 0u :
                                pp->merged_mesh && !pp->merged_mesh->triangles.empty());
                        first_occurrences.push_back(i);
                    }
                } else {
                    leaf = false;
                }
            }
            if (leaf) {
                const auto world = [&](std::size_t i) {
                    const pxr::GfMatrix4d xf = xforms[i] * pi_world_gf;
                    return usd_transform_to_core(_space, mat4d_to_core_mat4f(xf));
                };
                std::vector<std::uint32_t> template_indices(protos_resolved.size());
                for (const auto i : first_occurrences) {
                    const auto p = static_cast<std::size_t>(proto_indices[i]);
                    auto &pp = *protos_resolved[p];
                    const auto gid = ensure_proto_mesh_gid(pp);
                    template_indices[p] = partition_template(gid, world(i),
                        parent_vis_mask & pp.mesh_vis_mask,
                        parent_receiver || pp.mesh_receiver,
                        pp.local_bmin, pp.local_bmax);
                }
                const auto count = proto_indices.size();
                std::string prefix = reconcile_id_scratch.substr(0, id_prefix_len);
                if (depth > 0) prefix.push_back('/');
                prefix.append(pi_path).push_back('#');
                const PiPlacementHashPrefix seed{depth == 0 ? "pi0" : "piN", prefix};
                auto &digest = depth == 0 ? rec.depth0_hash : rec.nested_hash;
                for (std::size_t first = 0; first < count;) {
                    auto &chunk = writable_chunk();
                    const auto offset = chunk.size();
                    const auto n = std::min(kPartChunkCapacity - offset, count - first);
                    chunk.resize(offset + n);
                    constexpr std::size_t block_size = 4096;
                    std::vector<ReconcileChecksum128> checks((n + block_size - 1) / block_size);
                    std::vector<std::thread::id> workers(profile.active ? checks.size() : 0u);
                    psycles::parallel_for(checks.size(), [&](std::size_t block) {
                        if (profile.active) workers[block] = std::this_thread::get_id();
                        auto hasher = seed;
                        auto id = prefix;
                        const auto end = std::min(n, (block + 1) * block_size);
                        for (auto j = block * block_size; j < end; ++j) {
                            const auto i = first + j;
                            const auto p = static_cast<std::size_t>(proto_indices[i]);
                            chunk[offset + j] = partition_record(
                                world(i), template_indices[p], total_partitioned_count + i);
                            char buf[32];
                            const auto result = std::to_chars(buf, buf + sizeof(buf), active_ids[i]);
                            id.resize(prefix.size());
                            id.append(buf, static_cast<std::size_t>(result.ptr - buf));
                            hasher.add(checks[block], id);
                        }
                    });
                    profile.pi_workers.insert(workers.begin(), workers.end());
                    for (const auto &checksum : checks) digest.merge(checksum);
                    first += n;
                }
                if (depth == 0) rec.active_depth0 += count;
                else {
                    rec.nested_active += count;
                    out.stats.nested_pi_occurrences += count;
                }
                ++profile.pi_hash_prefixes;
                profile.pi_hash_reused_bytes += (count - 1u) * prefix.size();
                ++parallel_pi_groups;
                parallel_pi_records += count;
                total_partitioned_count += count;
                stats_out.emitted += count;
                rec.draw_items += count;
                total_pi_draw_items += count;
                return;
            }

            auto emit_unbatched_item = [&](PreparedProto *pp,
                                           int pidx,
                                           const pxr::GfMatrix4d &inst_world_gf,
                                           const Mat4f &inst_core,
                                           std::size_t item_prefix_len) {
                if (pp->has_mesh) {
                    const auto gid = ensure_proto_mesh_gid(*pp);
                    if (gid.value != 0u) {
                        const bool use_partition =
                            level_partition_eligible && pp->partition_eligible &&
                            !parent_caster &&
                            pp->extra_meshes.empty() && pp->curves.empty();
                        if (use_partition) {
                            stage_partitioned_instance(
                                gid,
                                inst_core,
                                parent_vis_mask & pp->mesh_vis_mask,
                                parent_receiver || pp->mesh_receiver,
                                pp->local_bmin,
                                pp->local_bmax,
                                stats_out.emitted);
                        } else {
                            stage_or_count_instance(
                                gid,
                                inst_core,
                                parent_vis_mask & pp->mesh_vis_mask,
                                parent_caster || pp->mesh_caster,
                                parent_receiver || pp->mesh_receiver,
                                stats_out.emitted);
                        }
                        ++rec.draw_items;
                        ++total_pi_draw_items;
                    }
                }
                for (auto &em : pp->extra_meshes) {
                    const auto egid = ensure_extra_mesh_gid(em);
                    if (egid.value != 0u) {
                        stage_or_count_instance(
                            egid,
                            inst_core,
                            parent_vis_mask & em.vis_mask,
                            parent_caster || em.caster,
                            parent_receiver || em.receiver,
                            stats_out.emitted);
                        ++rec.draw_items;
                        ++total_pi_draw_items;
                    }
                }
                for (const auto &cr : pp->curves) {
                    const Mat4f c_core = usd_transform_to_core(
                        _space, mat4d_to_core_mat4f(cr.rel_gf * inst_world_gf));
                    for (const auto cgid : cr.chunk_gids) {
                        stage_or_count_instance(
                            cgid,
                            c_core,
                            parent_vis_mask & cr.vis_mask,
                            parent_caster || cr.caster,
                            parent_receiver || cr.receiver,
                            stats_out.emitted);
                        ++rec.draw_items;
                        ++total_pi_draw_items;
                    }
                }
                const std::uint64_t next_mult =
                    parent_multiplier *
                    std::max<std::uint64_t>(
                        1ull,
                        (pidx >= 0 && static_cast<std::size_t>(pidx) < proto_occ_counts.size())
                            ? proto_occ_counts[static_cast<std::size_t>(pidx)]
                            : 1ull);
                for (const auto &np : pp->nested_pis) {
                    self(
                        self,
                        np.prim,
                        np.rel_gf * inst_world_gf,
                        parent_vis_mask & np.vis_mask,
                        parent_caster || np.caster,
                        parent_receiver || np.receiver,
                        depth + 1,
                        next_mult,
                        stats_out,
                        rec,
                        item_prefix_len);
                    reconcile_id_scratch.resize(item_prefix_len);
                }
            };

            struct BatchCandidate {
                PreparedProto *pp{nullptr};
                int pidx{0};
                pxr::GfMatrix4d inst_world_gf{};
                Mat4f inst_core{};
                std::uint32_t vis_mask{contract::all_ray_visibility};
                bool caster{false};
                bool receiver{false};
                Vec3f pos_core{};
                std::size_t item_prefix_len{};
            };
            bool batch_eligible = (depth == 0 && options.pi_spatial_batch);
            std::vector<BatchCandidate> batch_candidates;
            std::uint64_t batch_tris = 0ull;
            auto flush_batch_candidates = [&]() {
                for (const auto &bc : batch_candidates) {
                    emit_unbatched_item(
                        bc.pp, bc.pidx, bc.inst_world_gf, bc.inst_core,
                        bc.item_prefix_len);
                }
                std::vector<BatchCandidate>{}.swap(batch_candidates);
                batch_tris = 0ull;
                batch_eligible = false;
            };

            std::vector<std::uint32_t> capped_indices;
            bool use_capped_indices = false;
            if (depth == 0 && options.pi_max_instances_per_pi > 0ull &&
                proto_indices.size() > options.pi_max_instances_per_pi) {
                std::vector<std::uint32_t> kept_all;
                kept_all.reserve(proto_indices.size());
                for (std::size_t i = 0u; i < proto_indices.size(); ++i) {
                    const int pidx = proto_indices[i];
                    if (pidx < 0 ||
                        static_cast<std::size_t>(pidx) >= protos_resolved.size()) {
                        ++rec.skipped_invalid_proto_index;
                        ++out.stats.skipped_invalid_proto_index_instances;
                        continue;
                    }
                    PreparedProto *pp = protos_resolved[static_cast<std::size_t>(pidx)];
                    if (pp == nullptr ||
                        (!pp->has_mesh && pp->extra_meshes.empty() &&
                         pp->curves.empty() && pp->nested_pis.empty())) {
                        ++rec.skipped_empty_proto;
                        ++out.stats.skipped_empty_proto_instances;
                        continue;
                    }
                    if (pi_culler.enabled && pp->has_bounds) {
                        const pxr::GfMatrix4d inst_world_gf = xforms[i] * pi_world_gf;
                        const Mat4f inst_core = usd_transform_to_core(
                            _space, mat4d_to_core_mat4f(inst_world_gf));
                        const Vec3f c_core =
                            transform_point_mat4(inst_core, pp->bound_center_local);
                        const float r_core =
                            pp->bound_radius_local * max_core_axis_scale(inst_core);
                        if (!pi_culler.keeps_sphere(c_core, r_core)) {
                            ++stats_out.culled;
                            ++total_pi_culled;
                            ++rec.renderer_culled;
                            ++out.stats.renderer_culled_pi_instances;
                            continue;
                        }
                    }
                    kept_all.push_back(static_cast<std::uint32_t>(i));
                }
                if (kept_all.size() > options.pi_max_instances_per_pi) {
                    const std::size_t orig_kept = kept_all.size();
                    const std::size_t cap = static_cast<std::size_t>(
                        options.pi_max_instances_per_pi);
                    capped_indices.reserve(cap);
                    for (std::size_t k = 0u; k < cap; ++k) {
                        capped_indices.push_back(kept_all[(k * orig_kept) / cap]);
                    }
                    const std::uint64_t dropped =
                        static_cast<std::uint64_t>(orig_kept - cap);
                    stats_out.culled += dropped;
                    total_pi_culled += dropped;
                    rec.renderer_capped += dropped;
                    out.stats.renderer_capped_pi_instances += dropped;
                } else {
                    capped_indices = std::move(kept_all);
                }
                use_capped_indices = true;
            }

            const std::size_t loop_count =
                use_capped_indices ? capped_indices.size() : proto_indices.size();
            // A nested invocation must seed from its own full parent ID,
            // even when its ParsedPiCacheEntry is shared across placements.
            std::optional<PiPlacementHashPrefix> hash_prefix;
            for (std::size_t li = 0u; li < loop_count; ++li) {
                const std::size_t i =
                    use_capped_indices ? static_cast<std::size_t>(capped_indices[li]) : li;
                const int pidx = proto_indices[i];
                if (pidx < 0 ||
                    static_cast<std::size_t>(pidx) >= protos_resolved.size()) {
                    ++rec.skipped_invalid_proto_index;
                    ++out.stats.skipped_invalid_proto_index_instances;
                    if (!rec.logged_bad_proto) {
                        rec.logged_bad_proto = true;
                        std::cout << "[PI] ERROR invalid protoIndex=" << pidx
                                  << " (protos=" << protos_resolved.size() << ") at "
                                  << pi_path << '\n';
                    }
                    continue;
                }
                PreparedProto *pp = protos_resolved[static_cast<std::size_t>(pidx)];
                if (pp == nullptr ||
                    (!pp->has_mesh && pp->extra_meshes.empty() &&
                     pp->curves.empty() && pp->nested_pis.empty())) {
                    ++rec.skipped_empty_proto;
                    ++out.stats.skipped_empty_proto_instances;
                    if (!rec.logged_bad_proto) {
                        rec.logged_bad_proto = true;
                        std::cout << "[PI] ERROR empty prototype index=" << pidx
                                  << " at " << pi_path << '\n';
                    }
                    continue;
                }

                const pxr::GfMatrix4d inst_world_gf = xforms[i] * pi_world_gf;
                const Mat4f inst_core = usd_transform_to_core(
                    _space, mat4d_to_core_mat4f(inst_world_gf));

                if (!use_capped_indices && pi_culler.enabled && pp->has_bounds) {
                    const Vec3f c_core =
                        transform_point_mat4(inst_core, pp->bound_center_local);
                    const float r_core =
                        pp->bound_radius_local * max_core_axis_scale(inst_core);
                    if (!pi_culler.keeps_sphere(c_core, r_core)) {
                        ++stats_out.culled;
                        ++total_pi_culled;
                        ++rec.renderer_culled;
                        ++out.stats.renderer_culled_pi_instances;
                        continue;
                    }
                }

                reconcile_id_scratch.resize(id_prefix_len);
                if (depth > 0) {
                    reconcile_id_scratch.push_back('/');
                }
                reconcile_id_scratch.append(pi_path);
                reconcile_id_scratch.push_back('#');
                if (profile.fast && !hash_prefix) {
                    hash_prefix.emplace(depth == 0 ? "pi0" : "piN", reconcile_id_scratch);
                }
                char id_buf[32];
                const auto [ptr, ec] =
                    std::to_chars(id_buf, id_buf + sizeof(id_buf), active_ids[i]);
                if (ec == std::errc{}) {
                    reconcile_id_scratch.append(
                        id_buf, static_cast<std::size_t>(ptr - id_buf));
                }
                if (depth == 0) {
                    ++rec.active_depth0;
                    if (hash_prefix) {
                        hash_prefix->add(rec.depth0_hash, reconcile_id_scratch);
                    } else {
                        rec.depth0_hash.add("pi0", reconcile_id_scratch);
                        global_pi_depth0_hash.add("pi0", reconcile_id_scratch);
                    }
                } else {
                    ++rec.nested_active;
                    ++out.stats.nested_pi_occurrences;
                    if (hash_prefix) {
                        hash_prefix->add(rec.nested_hash, reconcile_id_scratch);
                    } else {
                        rec.nested_hash.add("piN", reconcile_id_scratch);
                        global_pi_nested_hash.add("piN", reconcile_id_scratch);
                    }
                }
                const std::size_t item_prefix_len = reconcile_id_scratch.size();

                if (batch_eligible) {
                    const bool mesh_only =
                        pp->has_mesh && pp->merged_mesh.has_value() &&
                        pp->extra_meshes.empty() && pp->curves.empty() &&
                        pp->nested_pis.empty();
                    const std::uint64_t inst_tris =
                        mesh_only ? static_cast<std::uint64_t>(
                                        pp->merged_mesh->triangles.size())
                                  : 0ull;
                    if (!mesh_only || inst_tris == 0ull ||
                        (batch_tris + inst_tris) > options.pi_bake_max_tris_per_pi) {
                        flush_batch_candidates();
                    } else {
                        const Vec3f pos_core =
                            pp->has_bounds
                                ? transform_point_mat4(inst_core, pp->bound_center_local)
                                : Vec3f{
                                      inst_core.elements[12u],
                                      inst_core.elements[13u],
                                      inst_core.elements[14u]};
                        batch_candidates.push_back(BatchCandidate{
                            .pp = pp,
                            .pidx = pidx,
                            .inst_world_gf = inst_world_gf,
                            .inst_core = inst_core,
                            .vis_mask = parent_vis_mask & pp->mesh_vis_mask,
                            .caster = parent_caster || pp->mesh_caster,
                            .receiver = parent_receiver || pp->mesh_receiver,
                            .pos_core = pos_core,
                            .item_prefix_len = item_prefix_len});
                        batch_tris += inst_tris;
                        continue;
                    }
                }

                emit_unbatched_item(pp, pidx, inst_world_gf, inst_core, item_prefix_len);
            }
            if (hash_prefix) {
                ++profile.pi_hash_prefixes;
                profile.pi_hash_reused_bytes += (hash_prefix->uses - 1u) * hash_prefix->prefix_size;
            }

            if (batch_eligible && !batch_candidates.empty()) {
                const std::size_t cand_cnt = batch_candidates.size();
                if (cand_cnt < 256u || batch_tris == 0ull ||
                    (batch_tris / static_cast<std::uint64_t>(cand_cnt)) >
                        options.pi_bake_max_tris_per_instance) {
                    flush_batch_candidates();
                } else {
                    using FlagKey = std::tuple<std::uint32_t, bool, bool>;
                    std::map<FlagKey, std::vector<std::size_t>> flag_groups;
                    for (std::size_t ci = 0u; ci < cand_cnt; ++ci) {
                        const auto &bc = batch_candidates[ci];
                        flag_groups[FlagKey{bc.vis_mask, bc.caster, bc.receiver}]
                            .push_back(ci);
                    }

                    const std::string pi_path = pi_prim.GetPath().GetString();
                    std::size_t patch_counter = 0u;
                    std::uint64_t batched_orig_cnt = 0ull;
                    std::uint64_t batched_tris_cnt = 0ull;

                    for (const auto &[fkey, group_idxs] : flag_groups) {
                        if (group_idxs.size() < 256u) {
                            for (const std::size_t ci : group_idxs) {
                                const auto &bc = batch_candidates[ci];
                                emit_unbatched_item(
                                    bc.pp, bc.pidx, bc.inst_world_gf, bc.inst_core,
                                    bc.item_prefix_len);
                            }
                            continue;
                        }

                        std::uint64_t group_tris = 0ull;
                        Vec3f gmin{
                            std::numeric_limits<float>::max(),
                            std::numeric_limits<float>::max(),
                            std::numeric_limits<float>::max()};
                        Vec3f gmax{
                            -std::numeric_limits<float>::max(),
                            -std::numeric_limits<float>::max(),
                            -std::numeric_limits<float>::max()};
                        for (const std::size_t ci : group_idxs) {
                            const auto &bc = batch_candidates[ci];
                            group_tris += bc.pp->merged_mesh->triangles.size();
                            gmin.x = std::min(gmin.x, bc.pos_core.x);
                            gmin.y = std::min(gmin.y, bc.pos_core.y);
                            gmin.z = std::min(gmin.z, bc.pos_core.z);
                            gmax.x = std::max(gmax.x, bc.pos_core.x);
                            gmax.y = std::max(gmax.y, bc.pos_core.y);
                            gmax.z = std::max(gmax.z, bc.pos_core.z);
                        }

                        const std::uint64_t target_tris =
                            std::max<std::uint64_t>(1ull, options.pi_patch_target_tris);
                        const std::uint64_t max_patch_tris = std::min<std::uint64_t>(
                            static_cast<std::uint64_t>(kMaxSingleMeshTris),
                            target_tris * 2ull);
                        const std::size_t target_cells = std::max<std::size_t>(
                            1u,
                            static_cast<std::size_t>(
                                (group_tris + target_tris - 1ull) / target_tris));

                        const float ex = std::max(1.0e-4f, gmax.x - gmin.x);
                        const float ey = std::max(1.0e-4f, gmax.y - gmin.y);
                        const float ez = std::max(1.0e-4f, gmax.z - gmin.z);
                        std::size_t nx = 1u, ny = 1u, nz = 1u;
                        while (nx * ny * nz < target_cells && nx * ny * nz < 4096u) {
                            const float sx = ex / static_cast<float>(nx);
                            const float sy = ey / static_cast<float>(ny);
                            const float sz = ez / static_cast<float>(nz);
                            if (sx >= sy && sx >= sz) {
                                ++nx;
                            } else if (sy >= sx && sy >= sz) {
                                ++ny;
                            } else {
                                ++nz;
                            }
                        }

                        std::unordered_map<std::size_t, std::vector<std::size_t>> cells;
                        for (const std::size_t ci : group_idxs) {
                            const Vec3f &p = batch_candidates[ci].pos_core;
                            const std::size_t ix = std::min<std::size_t>(
                                nx - 1u,
                                static_cast<std::size_t>(
                                    std::max(0.0f, (p.x - gmin.x) / ex) *
                                    static_cast<float>(nx)));
                            const std::size_t iy = std::min<std::size_t>(
                                ny - 1u,
                                static_cast<std::size_t>(
                                    std::max(0.0f, (p.y - gmin.y) / ey) *
                                    static_cast<float>(ny)));
                            const std::size_t iz = std::min<std::size_t>(
                                nz - 1u,
                                static_cast<std::size_t>(
                                    std::max(0.0f, (p.z - gmin.z) / ez) *
                                    static_cast<float>(nz)));
                            cells[ix + nx * (iy + ny * iz)].push_back(ci);
                        }

                        std::vector<std::vector<std::size_t>> patches;
                        patches.reserve(cells.size());
                        for (auto &[ckey, citems] : cells) {
                            (void)ckey;
                            patches.push_back(std::move(citems));
                        }
                        for (std::size_t pi_idx = 0u; pi_idx < patches.size(); ++pi_idx) {
                            while (patches[pi_idx].size() > 1u) {
                                std::uint64_t ctris = 0ull;
                                for (const std::size_t ci : patches[pi_idx]) {
                                    ctris += batch_candidates[ci].pp->merged_mesh->triangles.size();
                                }
                                if (ctris <= max_patch_tris) {
                                    break;
                                }
                                auto &vec = patches[pi_idx];
                                Vec3f cmin{
                                    std::numeric_limits<float>::max(),
                                    std::numeric_limits<float>::max(),
                                    std::numeric_limits<float>::max()};
                                Vec3f cmax{
                                    -std::numeric_limits<float>::max(),
                                    -std::numeric_limits<float>::max(),
                                    -std::numeric_limits<float>::max()};
                                for (const std::size_t ci : vec) {
                                    const Vec3f &p = batch_candidates[ci].pos_core;
                                    cmin.x = std::min(cmin.x, p.x);
                                    cmin.y = std::min(cmin.y, p.y);
                                    cmin.z = std::min(cmin.z, p.z);
                                    cmax.x = std::max(cmax.x, p.x);
                                    cmax.y = std::max(cmax.y, p.y);
                                    cmax.z = std::max(cmax.z, p.z);
                                }
                                const float dx = cmax.x - cmin.x;
                                const float dy = cmax.y - cmin.y;
                                const float dz = cmax.z - cmin.z;
                                const int axis =
                                    (dx >= dy && dx >= dz) ? 0 : ((dy >= dz) ? 1 : 2);
                                const std::size_t mid = vec.size() / 2u;
                                std::nth_element(
                                    vec.begin(),
                                    vec.begin() + static_cast<std::ptrdiff_t>(mid),
                                    vec.end(),
                                    [&](std::size_t a, std::size_t b) {
                                        const Vec3f &pa = batch_candidates[a].pos_core;
                                        const Vec3f &pb = batch_candidates[b].pos_core;
                                        if (axis == 0) return pa.x < pb.x;
                                        if (axis == 1) return pa.y < pb.y;
                                        return pa.z < pb.z;
                                    });
                                std::vector<std::size_t> right(
                                    vec.begin() + static_cast<std::ptrdiff_t>(mid),
                                    vec.end());
                                vec.resize(mid);
                                patches.push_back(std::move(right));
                            }
                        }

                        const auto [g_vis, g_caster, g_recv] = fkey;
                        for (const auto &pitems : patches) {
                            if (pitems.empty()) {
                                continue;
                            }
                            contract::TriangleMeshDesc patch_mesh;
                            patch_mesh.name =
                                pi_path + "#patch_" + std::to_string(patch_counter++);
                            std::map<contract::MaterialId, std::uint32_t> patch_slots;
                            for (const std::size_t ci : pitems) {
                                const auto &bc = batch_candidates[ci];
                                append_transformed_mesh(
                                    *bc.pp->merged_mesh,
                                    bc.inst_core,
                                    patch_mesh,
                                    patch_slots);
                            }
                            if (patch_mesh.triangles.empty()) {
                                continue;
                            }
                            if (!patch_mesh.uv.values.empty()) {
                                patch_mesh.uv.domain = MeshAttributeDomain::corner;
                                patch_mesh.default_uv_available = true;
                                patch_mesh.uv_layers["st"] = patch_mesh.uv;
                            }
                            const std::uint64_t ptris = patch_mesh.triangles.size();
                            out.stats.emitted_triangles += ptris;
                            batched_tris_cnt += ptris;
                            batched_orig_cnt += pitems.size();
                            const contract::GeometryId gid{_next_id++};
                            const std::string gkey = patch_mesh.name;
                            delta.emplace<contract::UpsertGeometry>(
                                gid, std::move(patch_mesh));
                            _geometry_ids.try_emplace(gkey, gid);
                            ++out.stats.emitted_geometries;
                            stage_or_count_instance(
                                gid,
                                Mat4f{},
                                g_vis,
                                g_caster,
                                g_recv,
                                stats_out.emitted);
                            ++rec.draw_items;
                            ++total_pi_draw_items;
                        }
                    }

                    if (patch_counter > 0u) {
                        rec.geometry_substitutions += batched_orig_cnt;
                        out.stats.geometry_substitutions += batched_orig_cnt;
                        std::cout << "[PI] Spatial-batched " << pi_path
                                  << ": instances=" << batched_orig_cnt
                                  << " -> patches=" << patch_counter
                                  << " (tris=" << batched_tris_cnt << ")\n";
                    }
                    std::vector<BatchCandidate>{}.swap(batch_candidates);
                }
            }
        };

        for (const auto &pend : pending_instancers) {
            PiExpandStats pstats{};
            PiReconcileState rec;
            rec.path = pend.prim.GetPath().GetString();
            placement_group = light_links.group(pend.prim.GetPath());
            reconcile_id_scratch.clear();
            expand_pi(
                expand_pi,
                pend.prim,
                pend.world_gf,
                pend.visibility_mask,
                pend.is_caustics_caster,
                pend.is_caustics_receiver,
                0,
                1ull,
                pstats,
                rec,
                0u);
            // Each placement contributes once to the current root. Its sum
            // (modulo 2^128), xor and count combine exactly for global audit.
            if (profile.fast) {
                global_pi_depth0_hash.merge(rec.depth0_hash);
                global_pi_nested_hash.merge(rec.nested_hash);
            }
            out.stats.reconcile_pis.push_back(UsdReconcilePiEntry{
                .path = rec.path,
                .raw_instances = rec.raw_instances,
                .authored_masked = rec.authored_masked,
                .active_depth0 = rec.active_depth0,
                .nested_active = rec.nested_active,
                .draw_items = rec.draw_items,
                .renderer_culled = rec.renderer_culled,
                .renderer_capped = rec.renderer_capped,
                .skipped_empty_proto = rec.skipped_empty_proto,
                .skipped_invalid_proto_index = rec.skipped_invalid_proto_index,
                .geometry_substitutions = rec.geometry_substitutions,
                .depth0_sum_hex = rec.depth0_hash.sum_hex(),
                .depth0_xor_hex = rec.depth0_hash.xor_hex(),
                .nested_sum_hex = rec.nested_hash.sum_hex(),
                .nested_xor_hex = rec.nested_hash.xor_hex()});
            std::cout << "[PI] " << rec.path
                      << " instances=" << pstats.emitted
                      << " masked=" << rec.authored_masked
                      << " culled=" << rec.renderer_culled
                      << " capped=" << rec.renderer_capped
                      << " empty_proto=" << rec.skipped_empty_proto
                      << " bad_pidx=" << rec.skipped_invalid_proto_index
                      << " protos=" << pstats.protos
                      << " nested_occ=" << rec.nested_active
                      << " nested_depth=" << pstats.max_depth << '\n';
        }
        nested_pi_cache.clear();
        profile.finish("pi_expand");
        if (parallel_pi) {
            std::cout << "PSYCLES_PARALLEL_PI groups=" << parallel_pi_groups
                      << " records=" << parallel_pi_records << '\n';
        }

        if (pi_culler.enabled) {
            std::cout << "[PI] APPROX frustum cull margin="
                      << options.pi_cull_frustum_margin_deg
                      << " kept=" << total_pi_emitted
                      << " culled=" << total_pi_culled << '\n';
        }
        const std::uint64_t total_tlas_instances =
            base_static_instances + total_pi_emitted + part_set->templates.size();
        out.stats.culled_pi_instances = total_pi_culled;
        std::cout << "[PI] total_pi_instances=" << total_pi_emitted
                  << " partitioned_pi_instances=" << total_partitioned_count
                  << " partitioned_templates=" << part_set->templates.size()
                  << " total_instances=" << total_tlas_instances
                  << " tlas_limit=" << options.tlas_instance_limit << '\n';

        if (total_tlas_instances > options.tlas_instance_limit) {
            const std::string diag =
                "TLAS instance limit exceeded: " +
                std::to_string(total_tlas_instances) + " > " +
                std::to_string(options.tlas_instance_limit) +
                "; restrict with --instancers-elements or "
                "--pi-cull-frustum-margin-deg (APPROX)";
            out.diagnostics.push_back(diag);
            out.ok = false;
            return out;
        }

        if (total_partitioned_count > 0ull) {
            if (total_partitioned_count > std::numeric_limits<std::uint32_t>::max()) {
                out.diagnostics.emplace_back("Partition placement count exceeds the uint32 index domain");
                out.ok = false;
                return out;
            }
            const bool audit_records = !options.reconcile_json_path.empty();
            ReconcileChecksum128 source_records;
            PartitionRecordTiming source_time;
            part_set->records.reserve(static_cast<std::size_t>(total_partitioned_count));
            for (auto &chunk : part_chunks) {
                if (audit_records && !source_time.measure([&] {
                    for (const auto &r : chunk) {
                        if (r.global_id != source_records.count || r.template_index >= part_set->templates.size()) {
                            return false;
                        }
                        hash_partition_record(source_records, r, part_set->templates[r.template_index]);
                    }
                    return true;
                })) {
                    out.diagnostics.push_back("Partition source GID or template mismatch at record " +
                                              std::to_string(source_records.count));
                    return out;
                }
                part_set->records.insert(
                    part_set->records.end(),
                    std::make_move_iterator(chunk.begin()),
                    std::make_move_iterator(chunk.end()));
                std::vector<contract::PartitionedInstanceRecord>{}.swap(chunk);
            }
            std::vector<std::vector<contract::PartitionedInstanceRecord>>{}.swap(part_chunks);
            profile.finish("partition_collect");

            auto centroid_of = [&](const contract::PartitionedInstanceRecord &r) noexcept -> Vec3f {
                const Vec3f &lc = part_template_metas[r.template_index].local_center;
                const auto &t = r.transform_3x4;
                return {
                    t[0] * lc.x + t[1] * lc.y + t[2] * lc.z + t[3],
                    t[4] * lc.x + t[5] * lc.y + t[6] * lc.z + t[7],
                    t[8] * lc.x + t[9] * lc.y + t[10] * lc.z + t[11]};
            };
            auto compute_centroid_bounds = [&](std::uint32_t first,
                                               std::uint32_t count,
                                               Vec3f &out_min,
                                               Vec3f &out_max) noexcept {
                out_min = {
                    std::numeric_limits<float>::max(),
                    std::numeric_limits<float>::max(),
                    std::numeric_limits<float>::max()};
                out_max = {
                    -std::numeric_limits<float>::max(),
                    -std::numeric_limits<float>::max(),
                    -std::numeric_limits<float>::max()};
                for (std::uint32_t i = 0u; i < count; ++i) {
                    const Vec3f c = centroid_of(part_set->records[first + i]);
                    out_min.x = std::min(out_min.x, c.x);
                    out_min.y = std::min(out_min.y, c.y);
                    out_min.z = std::min(out_min.z, c.z);
                    out_max.x = std::max(out_max.x, c.x);
                    out_max.y = std::max(out_max.y, c.y);
                    out_max.z = std::max(out_max.z, c.z);
                }
            };

            struct CellRange {
                std::uint32_t first{};
                std::uint32_t count{};
                Vec3f cmin{};
                Vec3f cmax{};
            };
            const std::uint32_t max_cells = std::clamp<std::uint32_t>(
                options.pi_partition_max_cells, 1u, 256u);
            const std::uint32_t max_per_cell = std::max<std::uint32_t>(
                options.pi_partition_max_insts_per_cell, 1u);

            std::vector<CellRange> cell_ranges;
            cell_ranges.reserve(max_cells);
            {
                Vec3f rmin{}, rmax{};
                compute_centroid_bounds(
                    0u, static_cast<std::uint32_t>(part_set->records.size()), rmin, rmax);
                cell_ranges.push_back(CellRange{
                    .first = 0u,
                    .count = static_cast<std::uint32_t>(part_set->records.size()),
                    .cmin = rmin,
                    .cmax = rmax});
            }

            auto split_range = [&](const CellRange &cur, std::uint32_t mid) {
                const float dx = cur.cmax.x - cur.cmin.x;
                const float dy = cur.cmax.y - cur.cmin.y;
                const float dz = cur.cmax.z - cur.cmin.z;
                const int axis = (dx >= dy && dx >= dz) ? 0 : ((dy >= dz) ? 1 : 2);
                auto begin_it = part_set->records.begin() + cur.first;
                auto mid_it = begin_it + mid;
                auto end_it = begin_it + cur.count;
                std::nth_element(
                    begin_it, mid_it, end_it,
                    [&](const contract::PartitionedInstanceRecord &a,
                        const contract::PartitionedInstanceRecord &b) noexcept {
                        const Vec3f ca = centroid_of(a);
                        const Vec3f cb = centroid_of(b);
                        if (axis == 0) return ca.x < cb.x;
                        if (axis == 1) return ca.y < cb.y;
                        return ca.z < cb.z;
                    });
                CellRange left{.first = cur.first, .count = mid};
                CellRange right{.first = cur.first + mid, .count = cur.count - mid};
                compute_centroid_bounds(left.first, left.count, left.cmin, left.cmax);
                compute_centroid_bounds(right.first, right.count, right.cmin, right.cmax);
                return std::pair{left, right};
            };

            while (cell_ranges.size() < max_cells) {
                std::size_t best_idx = 0u;
                std::uint32_t best_count = 0u;
                for (std::size_t ci = 0u; ci < cell_ranges.size(); ++ci) {
                    if (cell_ranges[ci].count > best_count) {
                        best_count = cell_ranges[ci].count;
                        best_idx = ci;
                    }
                }
                if (best_count < 2u) {
                    break;
                }
                // Children are strictly smaller. Tied largest ranges therefore
                // split in ascending index order before any child is eligible.
                // The ranges do not overlap and no worker resizes the vector.
                if (parallel_pi && best_count >= 8192u) {
                    std::vector<std::size_t> work;
                    const auto base = cell_ranges.size();
                    for (auto ci = best_idx; ci < base && base + work.size() < max_cells; ++ci) {
                        if (cell_ranges[ci].count == best_count) work.push_back(ci);
                    }
                    cell_ranges.resize(base + work.size());
                    psycles::parallel_for(work.size(), [&](std::size_t wi) {
                        const auto cur = cell_ranges[work[wi]];
                        const auto [left, right] = split_range(cur, cur.count / 2u);
                        cell_ranges[work[wi]] = left;
                        cell_ranges[base + wi] = right;
                    });
                } else {
                    const CellRange cur = cell_ranges[best_idx];
                    const auto [left, right] = split_range(cur, cur.count / 2u);
                    cell_ranges[best_idx] = left;
                    cell_ranges.push_back(right);
                }
            }

            profile.finish("partition_coarse");
            std::vector<CellRange> coarse_layout;
            std::uint32_t gap_splits = 0;
            const auto surface_area = [](Vec3f lo, Vec3f hi) {
                const double x = static_cast<double>(hi.x) - lo.x;
                const double y = static_cast<double>(hi.y) - lo.y;
                const double z = static_cast<double>(hi.z) - lo.z;
                return 2.0 * (x * y + y * z + x * z);
            };
            const auto include_bounds = [](Vec3f &lo, Vec3f &hi, Vec3f a, Vec3f b) {
                lo = {std::min(lo.x, a.x), std::min(lo.y, a.y), std::min(lo.z, a.z)};
                hi = {std::max(hi.x, b.x), std::max(hi.y, b.y), std::max(hi.z, b.z)};
            };
            if (const auto limit = options.pi_partition_page_records; limit != 0u) {
                coarse_layout = cell_ranges;
                std::sort(coarse_layout.begin(), coarse_layout.end(),
                          [](const auto &a, const auto &b) { return a.first < b.first; });
                part_set->coarse_cell_count = static_cast<std::uint32_t>(coarse_layout.size());
                struct PageGroup {
                    std::vector<CellRange> pages;
                    std::uint32_t gaps{};
                };
                constexpr unsigned bins = 16u;
                const auto coord = [](Vec3f p, unsigned axis) {
                    return axis == 0 ? p.x : (axis == 1 ? p.y : p.z);
                };
                struct Bucket {
                    Vec3f lo{}, hi{};
                    std::uint32_t count{};
                };
                const auto extend = [&](Bucket &dst, const Bucket &src) {
                    if (!src.count) return;
                    if (!dst.count) { dst = src; return; }
                    include_bounds(dst.lo, dst.hi, src.lo, src.hi);
                    dst.count += src.count;
                };
                const auto split_pages = [&](auto &&self, const CellRange &range, PageGroup &group) -> void {
                    if (range.count <= limit) { group.pages.push_back(range); return; }
                    // Keep the old split as an exact measured reference. For
                    // uniform density it fills pages without adding fragments.
                    const auto leaves = 1u + (range.count - 1u) / limit;
                    const auto mid = static_cast<std::uint32_t>(std::uint64_t{range.count} * (leaves / 2u) / leaves);
                    auto [left, right] = split_range(range, mid);
                    const bool linear = surface_area(range.cmin, range.cmax) == 0.0;
                    const auto cost = [&](Vec3f lo, Vec3f hi, std::uint32_t count) {
                        const double extent = std::max({hi.x - lo.x, hi.y - lo.y, hi.z - lo.z});
                        return count * (linear ? extent : surface_area(lo, hi));
                    };
                    const double balanced_cost = cost(left.cmin, left.cmax, left.count) +
                                                 cost(right.cmin, right.cmax, right.count);
                    if (balanced_cost > 0.0 && std::isfinite(balanced_cost)) {
                        std::array<double, 3> spans{}, bin_scales{};
                        std::array<std::array<Bucket, bins>, 3> histogram{};
                        for (unsigned axis = 0; axis < 3; ++axis) {
                            spans[axis] = static_cast<double>(coord(range.cmax, axis)) - coord(range.cmin, axis);
                            if (spans[axis] > 0.0) bin_scales[axis] = bins / spans[axis];
                        }
                        const auto bin_for = [&](Vec3f p, unsigned axis) {
                            const double pos = (static_cast<double>(coord(p, axis)) - coord(range.cmin, axis)) * bin_scales[axis];
                            return pos > 0.0 ? static_cast<unsigned>(std::min(pos, static_cast<double>(bins - 1u))) : 0u;
                        };
                        const auto begin = part_set->records.begin() + range.first;
                        const auto end = begin + range.count;
                        for (auto it = begin; it != end; ++it) {
                            const auto center = centroid_of(*it);
                            for (unsigned axis = 0; axis < 3; ++axis) {
                                if (spans[axis] > 0.0) {
                                    extend(histogram[axis][bin_for(center, axis)], Bucket{center, center, 1u});
                                }
                            }
                        }
                        // A candidate must separate a real centroid gap and
                        // reduce count-weighted child area by at least 5%.
                        // The population bound caps skewed recursion depth.
                        const auto min_child = std::max({1u, limit / 8u, range.count / 32u});
                        double best_cost = 0.95 * balanced_cost;
                        unsigned chosen_axis = 3u, chosen_bin = 0u;
                        for (unsigned axis = 0; axis < 3; ++axis) {
                            if (!(spans[axis] > 0.0)) continue;
                            std::array<Bucket, bins + 1u> suffix{};
                            for (unsigned i = bins; i > 0u; --i) {
                                suffix[i - 1u] = suffix[i];
                                extend(suffix[i - 1u], histogram[axis][i - 1u]);
                            }
                            Bucket prefix;
                            for (unsigned i = 0u; i + 1u < bins; ++i) {
                                if (!histogram[axis][i].count) continue;
                                extend(prefix, histogram[axis][i]);
                                const auto &rest = suffix[i + 1u];
                                if (std::min(prefix.count, rest.count) < min_child) continue;
                                const double gap = static_cast<double>(coord(rest.lo, axis)) - coord(prefix.hi, axis);
                                if (gap < spans[axis] / bins) continue;
                                const double candidate = cost(prefix.lo, prefix.hi, prefix.count) +
                                                         cost(rest.lo, rest.hi, rest.count);
                                if (candidate < best_cost) {
                                    best_cost = candidate;
                                    chosen_axis = axis;
                                    chosen_bin = i;
                                    left = {range.first, prefix.count, prefix.lo, prefix.hi};
                                    right = {range.first + prefix.count, rest.count, rest.lo, rest.hi};
                                }
                            }
                        }
                        if (chosen_axis < 3u) {
                            std::partition(begin, end, [&](const auto &record) {
                                return bin_for(centroid_of(record), chosen_axis) <= chosen_bin;
                            });
                            ++group.gaps;
                        }
                    }
                    self(self, left, group);
                    self(self, right, group);
                };
                std::vector<PageGroup> groups(coarse_layout.size());
                const auto split_one = [&](std::size_t i) {
                    split_pages(split_pages, coarse_layout[i], groups[i]);
                };
                if (parallel_pi && total_partitioned_count >= 8192u) {
                    psycles::parallel_for(groups.size(), split_one);
                } else {
                    for (std::size_t i = 0; i < groups.size(); ++i) split_one(i);
                }
                cell_ranges.clear();
                for (std::size_t i = 0; i < groups.size(); ++i) {
                    const auto &g = groups[i];
                    part_set->coarse_max_records = std::max(part_set->coarse_max_records, coarse_layout[i].count);
                    gap_splits += g.gaps;
                    cell_ranges.insert(cell_ranges.end(), g.pages.begin(), g.pages.end());
                }
            }
            profile.finish("partition_subpages");

            std::sort(
                cell_ranges.begin(), cell_ranges.end(),
                [](const CellRange &a, const CellRange &b) noexcept {
                    return a.first < b.first;
                });

            std::uint32_t max_cell_obs = 0u;
            std::uint32_t min_cell_obs = std::numeric_limits<std::uint32_t>::max();
            part_set->cells.resize(cell_ranges.size());
            for (const auto &cr : cell_ranges) {
                max_cell_obs = std::max(max_cell_obs, cr.count);
                min_cell_obs = std::min(min_cell_obs, cr.count);
            }
            const auto bound_cell = [&](std::size_t ci) {
                const auto &cr = cell_ranges[ci];
                Vec3f bmin{
                    std::numeric_limits<float>::max(),
                    std::numeric_limits<float>::max(),
                    std::numeric_limits<float>::max()};
                Vec3f bmax{
                    -std::numeric_limits<float>::max(),
                    -std::numeric_limits<float>::max(),
                    -std::numeric_limits<float>::max()};
                for (std::uint32_t k = 0u; k < cr.count; ++k) {
                    const auto &r = part_set->records[cr.first + k];
                    const auto &tm = part_template_metas[r.template_index];
                    const auto &t = r.transform_3x4;
                    const float xs[2]{tm.local_bmin.x, tm.local_bmax.x};
                    const float ys[2]{tm.local_bmin.y, tm.local_bmax.y};
                    const float zs[2]{tm.local_bmin.z, tm.local_bmax.z};
                    for (int xi = 0; xi < 2; ++xi) {
                        for (int yi = 0; yi < 2; ++yi) {
                            for (int zi = 0; zi < 2; ++zi) {
                                const float wx = t[0] * xs[xi] + t[1] * ys[yi] + t[2] * zs[zi] + t[3];
                                const float wy = t[4] * xs[xi] + t[5] * ys[yi] + t[6] * zs[zi] + t[7];
                                const float wz = t[8] * xs[xi] + t[9] * ys[yi] + t[10] * zs[zi] + t[11];
                                bmin.x = std::min(bmin.x, wx);
                                bmin.y = std::min(bmin.y, wy);
                                bmin.z = std::min(bmin.z, wz);
                                bmax.x = std::max(bmax.x, wx);
                                bmax.y = std::max(bmax.y, wy);
                                bmax.z = std::max(bmax.z, wz);
                            }
                        }
                    }
                }
                part_set->cells[ci] = contract::InstancedPartitionCell{
                    .bounds_min = bmin,
                    .bounds_max = bmax,
                    .first_record = cr.first,
                    .record_count = cr.count};
            };
            if (parallel_pi && total_partitioned_count >= 8192u) {
                psycles::parallel_for(cell_ranges.size(), bound_cell);
            } else {
                for (std::size_t ci = 0; ci < cell_ranges.size(); ++ci) bound_cell(ci);
            }

            if (!coarse_layout.empty()) {
                std::vector<std::uint32_t> occupancy;
                std::vector<double> area_ratios;
                occupancy.reserve(cell_ranges.size());
                area_ratios.reserve(cell_ranges.size());
                std::size_t next_page = 0;
                for (const auto &coarse : coarse_layout) {
                    const auto first_page = next_page;
                    Vec3f lo = part_set->cells[next_page].bounds_min;
                    Vec3f hi = part_set->cells[next_page].bounds_max;
                    const auto end_record = coarse.first + coarse.count;
                    while (next_page < part_set->cells.size() && part_set->cells[next_page].first_record < end_record) {
                        const auto &page = part_set->cells[next_page++];
                        occupancy.push_back(page.record_count);
                        include_bounds(lo, hi, page.bounds_min, page.bounds_max);
                    }
                    const auto parent_area = surface_area(lo, hi);
                    if (parent_area > 0.0) {
                        for (auto i = first_page; i < next_page; ++i) {
                            const auto &page = part_set->cells[i];
                            area_ratios.push_back(surface_area(page.bounds_min, page.bounds_max) / parent_area);
                        }
                    }
                }
                const auto distribution = [](auto &values) {
                    if (values.empty()) return std::string{"null"};
                    std::sort(values.begin(), values.end());
                    const auto n = values.size();
                    const double median = 0.5 * (static_cast<double>(values[(n - 1u) / 2u]) + values[n / 2u]);
                    std::ostringstream out;
                    out << "{\"min\":" << values.front() << ",\"median\":" << median << ",\"max\":" << values.back() << "}";
                    return out.str();
                };
                std::ostringstream summary;
                summary << "{\"record_limit\":" << options.pi_partition_page_records << ",\"coarse_cells\":"
                        << coarse_layout.size() << ",\"pages\":" << occupancy.size() << ",\"gap_splits\":" << gap_splits
                        << ",\"records_per_page\":" << distribution(occupancy) << ",\"page_to_coarse_area_samples\":"
                        << area_ratios.size() << ",\"page_to_coarse_area_ratio\":" << distribution(area_ratios) << "}";
                partition_page_summary = summary.str();
                std::cout << "[PI-Partition] subpages=" << partition_page_summary << '\n';
            }

            if (max_cell_obs > max_per_cell) {
                const std::string diag =
                    "Partitioned cell instance count (" + std::to_string(max_cell_obs) +
                    ") exceeds pi_partition_max_insts_per_cell (" +
                    std::to_string(max_per_cell) + ") with " +
                    std::to_string(part_set->cells.size()) + " cells";
                out.diagnostics.push_back(diag);
                out.ok = false;
                return out;
            }

            for (std::size_t ti = 0u; ti < part_set->templates.size(); ++ti) {
                const auto &ptpl = part_set->templates[ti];
                const auto &meta = part_template_metas[ti];
                contract::InstanceDesc tinst;
                tinst.name = "pi_part_tpl_" + std::to_string(ti);
                tinst.geometry = ptpl.geometry;
                tinst.transform = meta.first_transform;
                tinst.visibility_mask = ptpl.ray_visibility;
                tinst.light_links = light_links.links(meta.light_group);
                tinst.is_caustics_caster = meta.caster;
                tinst.is_caustics_receiver = meta.receiver;
                tinst.hidden_in_primary_tlas = true;
                delta.emplace<contract::UpsertInstance>(
                    ptpl.template_instance_id, std::move(tinst));
            }

            out.stats.partitioned_pi_instances = part_set->records.size();
            out.stats.partitioned_cells = part_set->cells.size();
            out.stats.partitioned_templates = part_set->templates.size();
            if (audit_records) {
                ReconcileChecksum128 paged;
                PartitionRecordTiming paged_time;
                const auto count = part_set->records.size();
                const auto words = count / 64u + (count % 64u != 0u);
                const bool valid = paged_time.measure([&] {
                    std::vector<std::uint64_t> seen(words, 0u);
                    for (const auto &cell : part_set->cells) {
                        if (cell.first_record > count || cell.record_count == 0u ||
                            cell.record_count > count - cell.first_record) return false;
                        for (std::size_t i = cell.first_record; i < std::size_t{cell.first_record} + cell.record_count; ++i) {
                            const auto &r = part_set->records[i];
                            if (r.global_id >= count || r.template_index >= part_set->templates.size()) return false;
                            const auto mask = std::uint64_t{1} << (r.global_id % 64u);
                            auto &word = seen[r.global_id / 64u];
                            if (word & mask) return false;
                            word |= mask;
                            hash_partition_record(paged, r, part_set->templates[r.template_index]);
                        }
                    }
                    // Repeated record offsets would repeat the same GID. Thus count
                    // unique GIDs over in-bounds ranges also proves full offset coverage.
                    return paged.count == count && paged.count == source_records.count &&
                           paged.sum_lo == source_records.sum_lo && paged.sum_hi == source_records.sum_hi &&
                           paged.xor_lo == source_records.xor_lo && paged.xor_hi == source_records.xor_hi;
                });
                if (!valid) {
                    out.diagnostics.push_back("Partition page coverage, GID, template or transform checksum mismatch after " +
                                              std::to_string(paged.count) + " records");
                    return out;
                }
                const auto digest_json = [](const ReconcileChecksum128 &d) {
                    return "{\"count\":" + std::to_string(d.count) + ",\"sum128\":\"" + d.sum_hex() +
                           "\",\"xor128\":\"" + d.xor_hex() + "\"}";
                };
                const auto cpu_ms = [](const PartitionRecordTiming &t) {
                    return t.thread_cpu_ms ? std::to_string(*t.thread_cpu_ms) : std::string{"null"};
                };
                std::ostringstream audit;
                audit << "{\"algorithm\":\"murmur3-x64-128-le-80-v1\",\"source\":" << digest_json(source_records)
                      << ",\"paged\":" << digest_json(paged) << ",\"pages\":" << part_set->cells.size()
                      << ",\"unique_gids\":" << paged.count << ",\"covered_record_offsets\":" << paged.count
                      << ",\"gid_bitset_bytes\":" << words * sizeof(std::uint64_t)
                      << ",\"source_wall_ms\":" << source_time.wall_ms << ",\"paged_wall_ms\":" << paged_time.wall_ms
                      << ",\"source_thread_cpu_ms\":" << cpu_ms(source_time)
                      << ",\"paged_thread_cpu_ms\":" << cpu_ms(paged_time) << "}";
                partition_record_summary = audit.str();
                std::cout << "[PI-Partition] record_audit=" << partition_record_summary << '\n';
            }
            std::cout << "[PI-Partition] cells=" << part_set->cells.size()
                      << " records=" << part_set->records.size()
                      << " templates=" << part_set->templates.size()
                      << " cell_insts=[" << min_cell_obs << ".." << max_cell_obs << "]\n";
            delta.emplace<contract::SetPartitionedInstances>(std::move(part_set));
            profile.finish("partition_bounds_and_audit");
        }

        if (profile.fast && !staged_pi_instances.empty()) {
            // Template commands are already present. Reserve the ordinary
            // placements and at most four remaining world/camera commands
            // together, before appending them in the original ID order.
            const auto needed = delta.commands.size() + staged_pi_instances.size() + 4u;
            if (needed > delta.commands.capacity()) {
                delta.commands.reserve(needed);
                ++profile.pi_command_reserves;
                profile.pi_command_relocated_entries += delta.commands.size();
            }
        }
        for (const auto &si : staged_pi_instances) {
            contract::InstanceDesc inst;
            inst.name = "pi";
            inst.geometry = si.gid;
            inst.transform = si.transform;
            inst.visibility_mask = si.visibility_mask;
            inst.light_links = light_links.links(si.light_group);
            inst.is_caustics_caster = si.is_caustics_caster;
            inst.is_caustics_receiver = si.is_caustics_receiver;
            const contract::InstanceId iid{_next_id++};
            delta.emplace<contract::UpsertInstance>(iid, std::move(inst));
            ++out.stats.emitted_instances;
            ++out.stats.emitted_pi_instances;
        }
        prepared_protos.clear();
    } else if (out.stats.emitted_instances > options.tlas_instance_limit) {
        const std::string diag =
            "TLAS instance limit exceeded: " +
            std::to_string(out.stats.emitted_instances) + " > " +
            std::to_string(options.tlas_instance_limit) +
            "; restrict with --instancers-elements or "
            "--pi-cull-frustum-margin-deg (APPROX)";
        out.diagnostics.push_back(diag);
        out.ok = false;
        return out;
    }

    base_networks.clear();
    profile.finish("instances_finalize");
    std::string lighting_dome;
    // Emit dual or single DomeLight world shader.
    if (!domes.empty()) {
        const DomeLightRecord *env_dome = nullptr;
        const DomeLightRecord *cam_dome = nullptr;
        // Camera visibility and root light linking are independent. Reserve
        // each restricted dome's allowed role before using shared domes.
        for (const auto &d : domes) {
            if (!d.camera_visible()) {
                if (!d.excludes_root && !env_dome) { env_dome = &d; }
            } else if (d.excludes_root) {
                if (!cam_dome || !cam_dome->excludes_root) { cam_dome = &d; }
            } else if (d.cam_vis && !cam_dome) {
                cam_dome = &d;
            }
        }
        for (const auto &d : domes) {
            if (!d.camera_visible() || d.excludes_root || &d == cam_dome) { continue; }
            if (!env_dome) {
                env_dome = &d;
            } else if (!cam_dome) {
                cam_dome = &d;
            }
        }
        if (!cam_dome && env_dome && env_dome->camera_visible()) { cam_dome = env_dome; }
        if (!env_dome && cam_dome && !cam_dome->excludes_root) { env_dome = cam_dome; }

        const auto background = [](const DomeLightRecord *d) -> BackgroundMaterialParams {
            if (!d) { return {.color = {}, .strength = 0.0f}; }
            return {.name = d->name,
                    .color = d->color,
                    .strength = d->strength,
                    .environment_image = d->image,
                    .environment_is_srgb = d->is_srgb,
                    .environment_rotation_rad = d->rotation_rad};
        };
        const contract::MaterialId wid{_next_id++};
        if (env_dome) { lighting_dome = env_dome->prim_path; }
        const auto env = background(env_dome);
        delta.emplace<contract::UpsertMaterial>(
            wid, env_dome == cam_dome ? dmb.build_background(env)
                                      : dmb.build_dual_background(env, background(cam_dome)));
        // Camera visibility can come from an independent backdrop. Only
        // the lighting dome supplies secondary visibility and lobe weights.
        auto lighting = env_dome ? env_dome->lighting : contract::WorldLightSettings{};
        const auto primary = contract::visibility_bit(contract::RayVisibility::camera);
        lighting.visibility_mask = (lighting.visibility_mask & ~primary) |
                                   (cam_dome ? primary : 0u);
        delta.emplace<contract::SetWorldShader>(wid, lighting);
        if (env_dome && env_dome->image) {
            if (const auto pit = env_previews.find(env_dome->image->value);
                pit != env_previews.end() && !pit->second.pixels.empty()) {
                contract::EnvironmentDesc ed;
                ed.name = env_dome->name;
                ed.width = pit->second.width;
                ed.height = pit->second.height;
                ed.pixels = pit->second.pixels;
                const Vec3f c = env_dome->color;
                if (c.x != 1.0f || c.y != 1.0f || c.z != 1.0f) {
                    for (auto &px : ed.pixels) {
                        px.x *= std::max(c.x, 0.0f);
                        px.y *= std::max(c.y, 0.0f);
                        px.z *= std::max(c.z, 0.0f);
                    }
                }
                delta.emplace<contract::SetEnvironment>(std::move(ed));
            }
        }
    } else {
        const contract::MaterialId wid{_next_id++};
        BackgroundMaterialParams default_bg;
        default_bg.name = "UsdDefaultWorld";
        default_bg.color = {0.03f, 0.03f, 0.03f};
        default_bg.strength = 1.0f;
        delta.emplace<contract::UpsertMaterial>(
            wid, dmb.build_background(default_bg));
        delta.emplace<contract::SetWorldShader>(wid);
    }

    if (preferred_camera) {
        delta.emplace<contract::SetActiveCamera>(*preferred_camera);
    } else if (!options.camera_name.empty()) {
        std::vector<std::string> avail_cams;
        avail_cams.reserve(_camera_ids.size());
        for (const auto &[cpath, cid] : _camera_ids) {
            static_cast<void>(cid);
            avail_cams.push_back(cpath);
        }
        std::sort(avail_cams.begin(), avail_cams.end());
        std::string cam_msg = "Requested camera '" + options.camera_name +
                              "' not found; falling back to default camera";
        if (!avail_cams.empty()) {
            cam_msg += " (available:";
            for (const auto &cp : avail_cams) {
                cam_msg.push_back(' ');
                cam_msg.append(cp);
            }
            cam_msg.push_back(')');
        }
        out.diagnostics.push_back(std::move(cam_msg));
        if (first_camera) {
            delta.emplace<contract::SetActiveCamera>(*first_camera);
        }
    } else if (first_camera) {
        delta.emplace<contract::SetActiveCamera>(*first_camera);
    }

    if (bad_subset) { return out; }
    out.stats.unknown_shader_ids.assign(
        unknown_shaders.begin(), unknown_shaders.end());
    if (options.strict && (!unknown_shaders.empty() || strict_material_failed)) {
        if (!unknown_shaders.empty()) {
            std::string joined;
            for (const auto &s : unknown_shaders) {
                if (!joined.empty()) joined += ", ";
                joined += s;
            }
            out.diagnostics.push_back(
                "Strict mode rejected unsupported USD shader ID(s): " + joined);
        }
        return out;
    }

    if (options.adaptive_subdivision) {
        std::ostringstream report;
        report << "OpenSubdiv adaptive meshes=" << subdivision_stats.meshes
               << " base_faces=" << subdivision_stats.faces
               << " triangles=" << subdivision_stats.triangles
               << " outside_faces=" << subdivision_stats.outside_faces
               << " mixed_rate_faces=" << subdivision_stats.varying_rate_faces
               << " max_edge_rate=" << subdivision_stats.max_edge_rate
               << " target_px=" << options.subdivision_pixel_error
               << " preserved_ptex_displacement_or_pi=" << subdivision_protected
               << " failed=" << subdivision_rejected;
        out.diagnostics.emplace_back(report.str());
        if (subdivision_rejected) { return out; }
    }
    light_links.bind(_light_ids, lighting_dome);
    profile.finish("world_and_camera");
    const auto apply_res = _database.apply(delta);
    const auto t_end = std::chrono::steady_clock::now();
    out.stats.parse_ms =
        std::chrono::duration<double, std::milli>(t_end - t_start).count();
    profile.report(t_end, global_pi_depth0_hash.count + global_pi_nested_hash.count);

    if (!apply_res.committed) {
        for (const auto &d : apply_res.diagnostics) {
            out.diagnostics.push_back(d.message);
        }
        return out;
    }

    if (!options.reconcile_json_path.empty()) {
        const std::filesystem::path rpath{options.reconcile_json_path};
        std::error_code ec;
        if (rpath.has_parent_path()) {
            std::filesystem::create_directories(rpath.parent_path(), ec);
        }
        std::ofstream ofs(rpath, std::ios::binary | std::ios::trunc);
        if (!ofs) {
            out.diagnostics.push_back(
                "Failed to write reconcile JSON manifest to '" +
                rpath.string() + "'");
            return out;
        }
        const std::uint64_t top_active = global_pi_depth0_hash.count;
        const std::uint64_t nested_active = global_pi_nested_hash.count;
        const std::uint64_t total_draw_items_manifest =
            pending_instancers.empty() ? 0ull : [&]() {
                std::uint64_t s = 0ull;
                for (const auto &pe : out.stats.reconcile_pis) {
                    s += pe.draw_items;
                }
                return s;
            }();
        ofs << "{\n"
            << "  \"schema\": \"psycles.usd_reconcile.v2\",\n"
            << "  \"usd_path\": \"" << escape_json_str(usd_path.string()) << "\",\n"
            << "  \"options\": {\n";
        if (options.adaptive_subdivision) {
            ofs << "    \"adaptive_subdivision\": true,\n"
                << "    \"adaptive_offscreen\": " << (options.adaptive_offscreen ? "true" : "false") << ",\n"
                << "    \"film_width\": " << options.film_width << ",\n"
                << "    \"film_height\": " << options.film_height << ",\n"
                << "    \"subdivision_pixel_error\": " << options.subdivision_pixel_error << ",\n";
        }
        ofs
            << "    \"include_point_instancers\": "
            << (options.include_point_instancers ? "true" : "false") << ",\n"
            << "    \"include_curves\": "
            << (options.include_curves ? "true" : "false") << ",\n"
            << "    \"include_volumes\": "
            << (options.include_volumes ? "true" : "false") << ",\n"
            << "    \"lossless_pi_partition\": "
            << (options.lossless_pi_partition ? "true" : "false") << ",\n"
            << "    \"element_filter\": \"" << escape_json_str(options.element_filter) << "\",\n"
            << "    \"curves_elements\": \"" << escape_json_str(options.curves_elements) << "\",\n"
            << "    \"instancers_elements\": \"" << escape_json_str(options.instancers_elements) << "\",\n"
            << "    \"pi_cull_frustum_margin_deg\": " << options.pi_cull_frustum_margin_deg << ",\n"
            << "    \"pi_max_instances_per_pi\": " << options.pi_max_instances_per_pi << ",\n"
            << "    \"pi_spatial_batch\": "
            << (options.pi_spatial_batch ? "true" : "false") << ",\n"
            << "    \"pi_nested_proto_bake_max_tris\": "
            << options.pi_nested_proto_bake_max_tris << ",\n"
            << "    \"pi_nested_fit_budget\": "
            << (options.pi_nested_fit_budget ? "true" : "false") << "\n"
            << "  },\n"
            << "  \"summary\": {\n"
            << "    \"authored_masked_pi_instances\": " << out.stats.authored_masked_pi_instances << ",\n"
            << "    \"renderer_culled_pi_instances\": " << out.stats.renderer_culled_pi_instances << ",\n"
            << "    \"renderer_capped_pi_instances\": " << out.stats.renderer_capped_pi_instances << ",\n"
            << "    \"skipped_empty_proto_instances\": " << out.stats.skipped_empty_proto_instances << ",\n"
            << "    \"skipped_invalid_proto_index_instances\": " << out.stats.skipped_invalid_proto_index_instances << ",\n"
            << "    \"geometry_substitutions\": " << out.stats.geometry_substitutions << ",\n"
            << "    \"skipped_point_instancers\": " << out.stats.skipped_point_instancers << ",\n"
            << "    \"skipped_curves\": " << out.stats.skipped_curves << ",\n"
            << "    \"skipped_volumes\": " << out.stats.skipped_volumes << ",\n"
            << "    \"unsupported_curves\": " << out.stats.unsupported_curves << ",\n"
            << "    \"emitted_geometries\": " << out.stats.emitted_geometries << ",\n"
            << "    \"emitted_instances\": " << out.stats.emitted_instances << ",\n"
            << "    \"emitted_pi_instances\": " << out.stats.emitted_pi_instances << ",\n"
            << "    \"partitioned_pi_instances\": " << out.stats.partitioned_pi_instances << ",\n"
            << "    \"partition_record_audit_version\": 1,\n"
            << (partition_record_summary.empty() ? "" : "    \"partition_record_audit\": " + partition_record_summary + ",\n")
            << (partition_page_summary.empty() ? "" : "    \"partition_subpages\": " + partition_page_summary + ",\n")
            << "    \"partitioned_cells\": " << out.stats.partitioned_cells << ",\n"
            << "    \"partitioned_templates\": " << out.stats.partitioned_templates << ",\n"
            << "    \"total_pi_draw_items\": " << total_draw_items_manifest << ",\n"
            << "    \"emitted_curves\": " << out.stats.emitted_curves << ",\n"
            << "    \"logical_curves\": " << out.stats.logical_curves << ",\n"
            << "    \"logical_volumes\": " << out.stats.logical_volumes << ",\n"
            << "    \"non_pi_meshes\": " << reconcile_non_pi_meshes_hash.count << ",\n"
            << "    \"non_pi_mesh_sum128\": \"" << reconcile_non_pi_meshes_hash.sum_hex() << "\",\n"
            << "    \"non_pi_mesh_xor128\": \"" << reconcile_non_pi_meshes_hash.xor_hex() << "\",\n"
            << "    \"non_pi_curve_prims\": " << reconcile_non_pi_curves_hash.count << ",\n"
            << "    \"non_pi_curve_sum128\": \"" << reconcile_non_pi_curves_hash.sum_hex() << "\",\n"
            << "    \"non_pi_curve_xor128\": \"" << reconcile_non_pi_curves_hash.xor_hex() << "\",\n"
            << "    \"volume_prims\": " << reconcile_volumes_hash.count << ",\n"
            << "    \"volume_sum128\": \"" << reconcile_volumes_hash.sum_hex() << "\",\n"
            << "    \"volume_xor128\": \"" << reconcile_volumes_hash.xor_hex() << "\",\n"
            << "    \"top_level_pi_count\": " << out.stats.reconcile_pis.size() << ",\n"
            << "    \"top_level_pi_active\": " << top_active << ",\n"
            << "    \"top_level_pi_sum128\": \"" << global_pi_depth0_hash.sum_hex() << "\",\n"
            << "    \"top_level_pi_xor128\": \"" << global_pi_depth0_hash.xor_hex() << "\",\n"
            << "    \"nested_pi_active\": " << nested_active << ",\n"
            << "    \"nested_pi_sum128\": \"" << global_pi_nested_hash.sum_hex() << "\",\n"
            << "    \"nested_pi_xor128\": \"" << global_pi_nested_hash.xor_hex() << "\"\n"
            << "  },\n"
            << "  \"curve_chunks_by_prim\": {";
        // Native USD instance proxies may share a stored curve geometry. Record
        // each attachment and read its actual strand count from the committed scene.
        bool first_curve = true;
        for (const auto &[path, chunks] : reconcile_curve_chunks) {
            ofs << (first_curve ? "\n" : ",\n") << "    \"" << escape_json_str(path) << "\": {";
            first_curve = false;
            for (std::size_t k = 0u; k < chunks.size(); ++k) {
                const auto gid = chunks[k];
                const auto &geom = _database.snapshot().curve_geometries.at(gid);
                ofs << (k ? ", " : "") << "\"" << gid.value << "\": " << geom.curve_first_key.size();
            }
            ofs << '}';
        }
        ofs << "\n  },\n  \"point_instancers\": [\n";
        for (std::size_t i = 0u; i < out.stats.reconcile_pis.size(); ++i) {
            const auto &pe = out.stats.reconcile_pis[i];
            ofs << "    {\n"
                << "      \"path\": \"" << escape_json_str(pe.path) << "\",\n"
                << "      \"raw_instances\": " << pe.raw_instances << ",\n"
                << "      \"authored_masked\": " << pe.authored_masked << ",\n"
                << "      \"active_depth0\": " << pe.active_depth0 << ",\n"
                << "      \"nested_active\": " << pe.nested_active << ",\n"
                << "      \"draw_items\": " << pe.draw_items << ",\n"
                << "      \"renderer_culled\": " << pe.renderer_culled << ",\n"
                << "      \"renderer_capped\": " << pe.renderer_capped << ",\n"
                << "      \"skipped_empty_proto\": " << pe.skipped_empty_proto << ",\n"
                << "      \"skipped_invalid_proto_index\": " << pe.skipped_invalid_proto_index << ",\n"
                << "      \"geometry_substitutions\": " << pe.geometry_substitutions << ",\n"
                << "      \"depth0_sum128\": \"" << pe.depth0_sum_hex << "\",\n"
                << "      \"depth0_xor128\": \"" << pe.depth0_xor_hex << "\",\n"
                << "      \"nested_sum128\": \"" << pe.nested_sum_hex << "\",\n"
                << "      \"nested_xor128\": \"" << pe.nested_xor_hex << "\"\n"
                << "    }" << ((i + 1u < out.stats.reconcile_pis.size()) ? "," : "") << "\n";
        }
        ofs << "  ]\n}\n";
        ofs.flush();
        if (!ofs) {
            out.diagnostics.push_back(
                "Error flushing reconcile JSON manifest to '" + rpath.string() + "'");
            return out;
        }
    }

    if (options.retain_stage_for_animation) {
        auto retained = std::make_shared<RetainedOpenUsdStage>();
        retained->stage = stage;
        retained->options = options;
        retained->space = _space;
        retained->ray_visibility = ray_visibility;
        retained->effective_enable_dof = effective_enable_dof;
        retained->cameras.reserve(_camera_ids.size());
        for (const auto &[cpath, cid] : _camera_ids) {
            retained->cameras.emplace_back(pxr::SdfPath(cpath), cid);
        }
        for (const auto &[ipath, iid] : _instance_ids) {
            const pxr::UsdPrim p = stage->GetPrimAtPath(pxr::SdfPath(ipath));
            if (p && world_transform_might_be_time_varying(p)) {
                retained->animated_instances.push_back(AnimatedInstanceEntry{
                    .prim_path = pxr::SdfPath(ipath),
                    .id = iid});
            }
        }
        for (const auto &le : emitted_lights_for_anim) {
            const pxr::UsdPrim p = stage->GetPrimAtPath(le.prim_path);
            if (!p) {
                continue;
            }
            bool varying = world_transform_might_be_time_varying(p);
            if (!varying) {
                for (const auto &attr : p.GetAttributes()) {
                    if (attr.ValueMightBeTimeVarying()) {
                        varying = true;
                        break;
                    }
                }
            }
            if (varying) {
                retained->animated_lights.push_back(le);
            }
        }
        _retained_openusd = std::move(retained);
    }

    out.ok = true;
    return out;
#endif
}

bool inspect_usd_prims(
    const std::filesystem::path &usd_path,
    std::string_view element_filter,
    std::ostream &out,
    std::string *error,
    UsdMaterialPurpose material_purpose,
    std::optional<double> time_code) {
#ifndef PSYCLES_HAS_OPENUSD
    (void)time_code;
    (void)usd_path;
    (void)element_filter;
    (void)material_purpose;
    (void)out;
    if (error != nullptr) {
        *error = "OpenUSD (pxr) support was not enabled at build time";
    }
    return false;
#else
    const UsdSample sample{time_code};
    if (is_apple_double(usd_path)) {
        if (error != nullptr) {
            *error = "Refusing AppleDouble metadata file '" + usd_path.string() + "'";
        }
        return false;
    }
    if (!std::filesystem::exists(usd_path)) {
        if (error != nullptr) {
            *error = "USD file does not exist: '" + usd_path.string() + "'";
        }
        return false;
    }
    const auto stage = pxr::UsdStage::Open(
        usd_path.string(), pxr::UsdStage::LoadAll);
    if (!stage) {
        if (error != nullptr) {
            *error = "OpenUSD failed to open stage '" + usd_path.string() + "'";
        }
        return false;
    }

    const RenderPurposes purposes{stage};
    const pxr::TfToken up_axis = pxr::UsdGeomGetStageUpAxis(stage);
    const double mpu = pxr::UsdGeomGetStageMetersPerUnit(stage);
    const UsdStageSpace inspect_space{
        .up_axis = (up_axis == pxr::UsdGeomTokens->z) ? UsdUpAxis::z : UsdUpAxis::y,
        .meters_per_unit = static_cast<float>(mpu > 0.0 ? mpu : 1.0)};
    pxr::UsdGeomXformCache xf_inspect{sample.time()};
    auto root_prim = stage->GetDefaultPrim();
    if (!root_prim) {
        for (const auto &child : stage->GetPseudoRoot().GetChildren()) {
            root_prim = child;
            break;
        }
    }
    const std::string root_path_str =
        root_prim ? root_prim.GetPath().GetString() : std::string{};
    const auto filter_tokens = split_filter_tokens(element_filter);

    out << "USD Stage Inspect: " << usd_path.string()
        << " upAxis=" << up_axis.GetString()
        << " metersPerUnit=" << mpu
        << " defaultPrim=" << (root_prim ? root_path_str : "<none>") << '\n';

    struct ElemMeshSummary {
        std::uint64_t meshes{};
        std::uint64_t total_faces{};
        std::map<std::string, std::uint64_t> schemes;
        std::uint64_t with_creases{};
        std::uint64_t with_corners{};
        std::map<std::string, std::uint64_t> normal_sources;
        std::uint64_t with_disp_map{};
        std::set<std::string> disp_examples;
        std::set<std::string> alphas_lt1;
    };
    std::map<std::string, ElemMeshSummary> elem_meshes;
    std::uint64_t total_meshes = 0u;
    std::uint64_t total_curves_prims = 0u;
    std::uint64_t total_curve_strands = 0u;
    std::uint64_t total_pi = 0u;
    std::uint64_t total_pi_instances = 0u;

    auto element_bucket_for_path = [&](const std::string &pstr) -> std::string {
        if (!root_path_str.empty() && pstr.starts_with(root_path_str + "/")) {
            const std::size_t start = root_path_str.size() + 1u;
            const std::size_t slash = pstr.find('/', start);
            return (slash == std::string::npos)
                       ? pstr.substr(start)
                       : pstr.substr(start, slash - start);
        }
        const std::size_t start = pstr.starts_with('/') ? 1u : 0u;
        const std::size_t slash = pstr.find('/', start);
        return (slash == std::string::npos)
                   ? pstr.substr(start)
                   : pstr.substr(start, slash - start);
    };

    auto mat_summary = [&](const pxr::UsdPrim &prim,
                           std::string &out_mat_path,
                           std::optional<float> &out_alpha,
                           std::string &out_disp_map,
                           std::optional<float> &out_disp_scale) {
        const pxr::UsdShadeMaterial mat =
            pxr::UsdShadeMaterialBindingAPI(prim).ComputeBoundMaterial(
                material_binding_purpose(material_purpose));
        if (!mat) {
            out_mat_path = "<unbound>";
            return;
        }
        out_mat_path = mat.GetPrim().GetPath().GetString();
        auto read_alpha = [&](const pxr::UsdShadeInput &in) {
            if (!in) return;
            pxr::VtValue v;
            if (sample.attribute(in.GetAttr(), &v) && !v.IsEmpty()) {
                if (v.IsHolding<float>()) out_alpha = v.UncheckedGet<float>();
                else if (v.IsHolding<double>()) {
                    out_alpha = static_cast<float>(v.UncheckedGet<double>());
                }
            }
        };
        if (const auto in = mat.GetInput(pxr::TfToken("alpha"))) read_alpha(in);
        if (const auto in = mat.GetInput(pxr::TfToken("opacity"))) read_alpha(in);
        if (const auto in = mat.GetInput(pxr::TfToken("displacementMap"))) {
            pxr::VtValue v;
            if (sample.attribute(in.GetAttr(), &v) &&
                v.IsHolding<pxr::SdfAssetPath>()) {
                out_disp_map = v.UncheckedGet<pxr::SdfAssetPath>().GetAssetPath();
            }
        }
        if (const auto in = mat.GetInput(pxr::TfToken("dispScale"))) {
            pxr::VtValue v;
            if (sample.attribute(in.GetAttr(), &v) && !v.IsEmpty()) {
                if (v.IsHolding<float>()) out_disp_scale = v.UncheckedGet<float>();
                else if (v.IsHolding<double>()) {
                    out_disp_scale = static_cast<float>(v.UncheckedGet<double>());
                }
            }
        }
        const pxr::UsdGeomPrimvarsAPI pv_api(prim);
        if (const auto pv = pv_api.GetPrimvar(pxr::TfToken("displacementMap"));
            pv && pv.HasAuthoredValue()) {
            pxr::VtValue v;
            if (sample.primvar(pv, &v, false) &&
                v.IsHolding<pxr::SdfAssetPath>()) {
                out_disp_map = v.UncheckedGet<pxr::SdfAssetPath>().GetAssetPath();
            }
        }
        if (const auto pv = pv_api.GetPrimvar(pxr::TfToken("dispScale"));
            pv && pv.HasAuthoredValue()) {
            pxr::VtValue v;
            if (sample.primvar(pv, &v, false) && !v.IsEmpty()) {
                if (v.IsHolding<float>()) out_disp_scale = v.UncheckedGet<float>();
                else if (v.IsHolding<double>()) {
                    out_disp_scale = static_cast<float>(v.UncheckedGet<double>());
                }
            }
        }
        // Also inspect displacement output connected shader if disp_scale / disp_map missing.
        static const pxr::TfToken kRi("ri");
        pxr::UsdShadeOutput d_out = mat.GetDisplacementOutput(kRi);
        if (!d_out || !d_out.HasConnectedSource()) {
            d_out = mat.GetDisplacementOutput();
        }
        if (d_out && d_out.HasConnectedSource()) {
            pxr::UsdShadeConnectableAPI src;
            pxr::TfToken src_name;
            pxr::UsdShadeAttributeType src_type{};
            if (d_out.GetConnectedSource(&src, &src_name, &src_type) && src.GetPrim()) {
                pxr::UsdShadeShader ds(src.GetPrim());
                if (ds) {
                    for (const auto &din : ds.GetInputs()) {
                        const std::string b = din.GetBaseName().GetString();
                        if ((b == "dispAmount" || b == "scale" || b == "dispScale") && !out_disp_scale) {
                            pxr::VtValue v;
                            if (sample.attribute(din.GetAttr(), &v) &&
                                v.IsHolding<float>()) {
                                out_disp_scale = v.UncheckedGet<float>();
                            }
                        }
                    }
                }
            }
        }
    };

    auto range = pxr::UsdPrimRange::Stage(
        stage, pxr::UsdTraverseInstanceProxies());
    for (auto it = range.begin(); it != range.end(); ++it) {
        const pxr::UsdPrim prim = *it;
        if (prim.IsPseudoRoot()) continue;
        if (!prim.IsActive()) {
            it.PruneChildren();
            continue;
        }
        if (prim.IsA<pxr::UsdGeomImageable>()) {
            const pxr::UsdGeomImageable img(prim);
            pxr::TfToken tok;
            if (sample.attribute(img.GetVisibilityAttr(), &tok) &&
                tok == pxr::UsdGeomTokens->invisible) {
                it.PruneChildren();
                continue;
            }
        }
        if (!purposes.accepts(it) || !selected_stage_prim(filter_tokens, it)) {
            continue;
        }

        const std::string elem = element_bucket_for_path(prim.GetPath().GetString());
        if (prim.IsA<pxr::UsdGeomPointInstancer>()) {
            const pxr::UsdGeomPointInstancer pi(prim);
            pxr::VtArray<pxr::GfVec3f> pos;
            sample.attribute(pi.GetPositionsAttr(), &pos);
            pxr::VtArray<int> pidx_arr;
            sample.attribute(pi.GetProtoIndicesAttr(), &pidx_arr);
            pxr::VtArray<std::int64_t> inv;
            sample.attribute(pi.GetInvisibleIdsAttr(), &inv);
            pxr::SdfPathVector protos;
            pi.GetPrototypesRel().GetTargets(&protos);
            pxr::VtArray<pxr::GfQuath> qh;
            pxr::VtArray<pxr::GfQuatf> qf;
            const bool has_qh =
                sample.attribute(pi.GetOrientationsAttr(), &qh) && !qh.empty();
            const bool has_qf =
                !has_qh && sample.attribute(pi.GetOrientationsAttr(), &qf) && !qf.empty();
            const std::size_t pi_cnt = !pos.empty() ? pos.size() : pidx_arr.size();
            ++total_pi;
            total_pi_instances += pi_cnt;
            out << "[PointInstancer] " << prim.GetPath().GetString()
                << " count=" << pi_cnt
                << " invisible=" << inv.size()
                << " protos=" << protos.size()
                << " orient=" << (has_qh ? "quath" : (has_qf ? "quatf" : "none"))
                << '\n';
            for (std::size_t pi_i = 0u; pi_i < protos.size(); ++pi_i) {
                const auto pprim = stage->GetPrimAtPath(protos[pi_i]);
                std::uint64_t p_meshes = 0u, p_curves = 0u, p_nested_pi = 0u;
                std::string p_mat;
                std::optional<float> p_alpha;
                std::string p_dm;
                std::optional<float> p_ds;
                if (pprim) {
                    const auto proto_range = pxr::UsdPrimRange(pprim, pxr::UsdTraverseInstanceProxies());
                    for (auto sub_it = proto_range.begin(); sub_it != proto_range.end(); ++sub_it) {
                        if (!purposes.accepts(sub_it)) { continue; }
                        const auto &sub = *sub_it;
                        if (sub.IsA<pxr::UsdGeomMesh>()) {
                            ++p_meshes;
                            if (p_mat.empty()) mat_summary(sub, p_mat, p_alpha, p_dm, p_ds);
                        } else if (sub.IsA<pxr::UsdGeomCurves>()) {
                            ++p_curves;
                            if (p_mat.empty()) mat_summary(sub, p_mat, p_alpha, p_dm, p_ds);
                        } else if (sub.IsA<pxr::UsdGeomPointInstancer>()) {
                            ++p_nested_pi;
                        }
                    }
                }
                out << "  proto[" << pi_i << "]: " << protos[pi_i].GetString()
                    << " meshes=" << p_meshes << " curves=" << p_curves
                    << " nested_pi=" << p_nested_pi
                    << " mat=" << (p_mat.empty() ? "<none>" : p_mat);
                if (p_alpha) out << " alpha=" << *p_alpha;
                out << '\n';
            }
            it.PruneChildren();
            continue;
        }

        if (prim.IsA<pxr::UsdGeomCurves>()) {
            const pxr::UsdGeomCurves curves(prim);
            pxr::VtArray<int> counts;
            sample.attribute(curves.GetCurveVertexCountsAttr(), &counts);
            const auto resolved_widths = read_curve_widths(sample, curves);
            const auto &widths = resolved_widths.values;
            pxr::TfToken ctype, basis, wrap;
            if (const pxr::UsdGeomBasisCurves source{prim}; source) {
                sample.attribute(source.GetTypeAttr(), &ctype);
                sample.attribute(source.GetBasisAttr(), &basis);
                sample.attribute(source.GetWrapAttr(), &wrap);
            } else {
                ctype = prim.GetTypeName();
            }
            int min_cv = counts.empty() ? 0 : counts[0], max_cv = min_cv;
            for (int c : counts) {
                min_cv = std::min(min_cv, c);
                max_cv = std::max(max_cv, c);
            }
            float min_w = widths.empty() ? 0.0f : widths[0], max_w = min_w;
            for (float w : widths) {
                min_w = std::min(min_w, w);
                max_w = std::max(max_w, w);
            }
            std::string mat_path, dm;
            std::optional<float> alpha, ds;
            mat_summary(prim, mat_path, alpha, dm, ds);
            ++total_curves_prims;
            total_curve_strands += counts.size();
            out << "[" << prim.GetTypeName().GetString() << "] " << prim.GetPath().GetString()
                << " curves=" << counts.size()
                << " cv=[" << min_cv << "," << max_cv << "]"
                << " type=" << ctype.GetString()
                << " basis=" << basis.GetString()
                << " wrap=" << wrap.GetString()
                << " widths=(" << resolved_widths.interpolation.GetString()
                << ", n=" << widths.size() << ", [" << min_w << "," << max_w << "])"
                << " mat=" << mat_path;
            if (alpha) out << " alpha=" << *alpha;
            out << '\n';
            continue;
        }

        if (prim.IsA<pxr::UsdGeomMesh>()) {
            const pxr::UsdGeomMesh mesh(prim);
            pxr::VtArray<int> fvc;
            sample.attribute(mesh.GetFaceVertexCountsAttr(), &fvc);
            pxr::TfToken scheme, interp_boundary;
            sample.attribute(mesh.GetSubdivisionSchemeAttr(), &scheme);
            sample.attribute(mesh.GetInterpolateBoundaryAttr(), &interp_boundary);
            pxr::VtArray<float> crease_s, corner_s;
            sample.attribute(mesh.GetCreaseSharpnessesAttr(), &crease_s);
            sample.attribute(mesh.GetCornerSharpnessesAttr(), &corner_s);

            std::string nsrc = "none";
            const pxr::UsdGeomPrimvarsAPI pv_api(prim);
            if (const auto pv = pv_api.GetPrimvar(pxr::TfToken("normals"));
                pv && pv.HasAuthoredValue()) {
                nsrc = "primvar:" + pv.GetInterpolation().GetString() +
                       (pv.IsIndexed() ? "(indexed)" : "");
            } else {
                pxr::VtArray<pxr::GfVec3f> nrm;
                if (mesh.GetNormalsAttr().HasAuthoredValue() &&
                    sample.attribute(mesh.GetNormalsAttr(), &nrm) &&
                    !nrm.empty()) {
                    nsrc = "attr:" + mesh.GetNormalsInterpolation().GetString();
                }
            }

            std::string mat_path, dm;
            std::optional<float> alpha, ds;
            mat_summary(prim, mat_path, alpha, dm, ds);
            auto &es = elem_meshes[elem];
            ++es.meshes;
            ++total_meshes;
            es.total_faces += fvc.size();
            ++es.schemes[scheme.IsEmpty() ? "default" : scheme.GetString()];
            if (!crease_s.empty()) ++es.with_creases;
            if (!corner_s.empty()) ++es.with_corners;
            ++es.normal_sources[nsrc];
            if (!dm.empty() || (ds && std::abs(*ds) > 0.0f)) {
                ++es.with_disp_map;
                if (es.disp_examples.size() < 4u) {
                    std::ostringstream oss;
                    oss << prim.GetName().GetString()
                        << "(scale=" << (ds ? *ds : 0.0f)
                        << ",map=" << (dm.empty() ? "<none>" : dm) << ")";
                    es.disp_examples.insert(oss.str());
                }
            }
            if (alpha && *alpha < 0.999f) {
                es.alphas_lt1.insert(mat_path + "=" + std::to_string(*alpha));
            }
            if (!filter_tokens.empty() && es.meshes <= 8u) {
                pxr::VtArray<pxr::GfVec3f> pts;
                pxr::VtArray<int> fvi;
                sample.attribute(mesh.GetPointsAttr(), &pts);
                sample.attribute(mesh.GetFaceVertexIndicesAttr(), &fvi);
                pxr::TfToken orient = pxr::UsdGeomTokens->rightHanded;
                sample.attribute(mesh.GetOrientationAttr(), &orient);
                const Mat4f wc = usd_transform_to_core(
                    inspect_space,
                    mat4d_to_core_mat4f(
                        sample.world(xf_inspect, prim)));
                Vec3f lmin{1e30f, 1e30f, 1e30f}, lmax{-1e30f, -1e30f, -1e30f};
                Vec3f wmin{1e30f, 1e30f, 1e30f}, wmax{-1e30f, -1e30f, -1e30f};
                for (const auto &p : pts) {
                    lmin = {std::min(lmin.x, p[0]), std::min(lmin.y, p[1]), std::min(lmin.z, p[2])};
                    lmax = {std::max(lmax.x, p[0]), std::max(lmax.y, p[1]), std::max(lmax.z, p[2])};
                    const Vec3f wp = transform_point_mat4(wc, {p[0], p[1], p[2]});
                    wmin = {std::min(wmin.x, wp.x), std::min(wmin.y, wp.y), std::min(wmin.z, wp.z)};
                    wmax = {std::max(wmax.x, wp.x), std::max(wmax.y, wp.y), std::max(wmax.z, wp.z)};
                }
                Vec3f fn{0.0f, 0.0f, 0.0f};
                if (!fvc.empty() && fvc[0] >= 3 && fvi.size() >= static_cast<std::size_t>(fvc[0])) {
                    const Vec3f p0 = transform_point_mat4(wc, {pts[fvi[0]][0], pts[fvi[0]][1], pts[fvi[0]][2]});
                    const Vec3f p1 = transform_point_mat4(wc, {pts[fvi[1]][0], pts[fvi[1]][1], pts[fvi[1]][2]});
                    const Vec3f p2 = transform_point_mat4(wc, {pts[fvi[2]][0], pts[fvi[2]][1], pts[fvi[2]][2]});
                    const Vec3f e1{p1.x - p0.x, p1.y - p0.y, p1.z - p0.z};
                    const Vec3f e2{p2.x - p0.x, p2.y - p0.y, p2.z - p0.z};
                    fn = {e1.y * e2.z - e1.z * e2.y, e1.z * e2.x - e1.x * e2.z, e1.x * e2.y - e1.y * e2.x};
                    if (orient == pxr::UsdGeomTokens->leftHanded) fn = {-fn.x, -fn.y, -fn.z};
                    const float fl = std::sqrt(fn.x * fn.x + fn.y * fn.y + fn.z * fn.z);
                    if (fl > 1e-12f) fn = {fn.x / fl, fn.y / fl, fn.z / fl};
                }
                out << "[MeshDetail] " << prim.GetPath().GetString()
                    << " faces=" << fvc.size() << " pts=" << pts.size()
                    << " orient=" << orient.GetString()
                    << " subdiv=" << (scheme.IsEmpty() ? "default" : scheme.GetString())
                    << " local_aabb=(" << lmin.x << "," << lmin.y << "," << lmin.z << ")..("
                    << lmax.x << "," << lmax.y << "," << lmax.z << ")"
                    << " world_aabb=(" << wmin.x << "," << wmin.y << "," << wmin.z << ")..("
                    << wmax.x << "," << wmax.y << "," << wmax.z << ")"
                    << " first_tri_world_n=(" << fn.x << "," << fn.y << "," << fn.z << ")\n";
            }
        }
    }

    for (const auto &[elem, es] : elem_meshes) {
        out << "[ElementMeshes] " << elem
            << " meshes=" << es.meshes
            << " faces=" << es.total_faces
            << " creases=" << es.with_creases
            << " corners=" << es.with_corners
            << " disp=" << es.with_disp_map
            << " schemes={";
        bool first = true;
        for (const auto &[k, v] : es.schemes) {
            if (!first) out << ",";
            out << k << ":" << v;
            first = false;
        }
        out << "} normals={";
        first = true;
        for (const auto &[k, v] : es.normal_sources) {
            if (!first) out << ",";
            out << k << ":" << v;
            first = false;
        }
        out << "}";
        if (!es.disp_examples.empty()) {
            out << " disp_samples=[";
            first = true;
            for (const auto &s : es.disp_examples) {
                if (!first) out << "; ";
                out << s;
                first = false;
            }
            out << "]";
        }
        if (!es.alphas_lt1.empty()) {
            out << " alpha_lt1=[";
            first = true;
            for (const auto &s : es.alphas_lt1) {
                if (!first) out << "; ";
                out << s;
                first = false;
            }
            out << "]";
        }
        out << '\n';
    }
    out << "Inspect Summary: total_meshes=" << total_meshes
        << " total_basis_curves_prims=" << total_curves_prims
        << " total_curve_strands=" << total_curve_strands
        << " total_point_instancers=" << total_pi
        << " total_pi_instances=" << total_pi_instances << '\n';
    return true;
#endif
}

bool verify_usd_reconciliation(
    const std::filesystem::path &usd_path,
    const std::filesystem::path &reconcile_json_path,
    const UsdLoadOptions &options,
    std::string *diagnostic) {
#ifndef PSYCLES_HAS_OPENUSD
    (void)usd_path;
    (void)reconcile_json_path;
    (void)options;
    if (diagnostic != nullptr) {
        *diagnostic = "OpenUSD (pxr) support was not enabled at build time";
    }
    return false;
#else
    const UsdSample sample{options.time_code};
    auto fail = [&](const std::string &msg) {
        if (diagnostic != nullptr) {
            *diagnostic = msg;
        }
        return false;
    };

    if (is_apple_double(usd_path)) {
        return fail("Refusing AppleDouble USD path '" + usd_path.string() + "'");
    }
    if (!std::filesystem::exists(usd_path)) {
        return fail("USD file does not exist: '" + usd_path.string() + "'");
    }
    if (!std::filesystem::exists(reconcile_json_path)) {
        return fail("Reconcile manifest does not exist: '" +
                    reconcile_json_path.string() + "'");
    }

    std::ifstream ifs(reconcile_json_path, std::ios::binary);
    if (!ifs) {
        return fail("Failed to open reconcile manifest '" +
                    reconcile_json_path.string() + "'");
    }
    std::ostringstream ss;
    ss << ifs.rdbuf();
    const std::string json_src = ss.str();

    struct ManifestData {
        std::string schema;
        bool opt_include_pi{true};
        bool opt_include_curves{true};
        bool opt_include_volumes{true};
        bool opt_spatial_batch{false};
        bool opt_nested_fit{false};
        double opt_frustum_margin{-1.0};
        std::uint64_t opt_max_insts_per_pi{0ull};
        std::string opt_element_filter;
        std::string opt_curves_elements;
        std::string opt_instancers_elements;

        std::uint64_t renderer_culled{0ull};
        std::uint64_t renderer_capped{0ull};
        std::uint64_t skipped_empty_proto{0ull};
        std::uint64_t skipped_invalid_proto{0ull};
        std::uint64_t geometry_substitutions{0ull};
        std::uint64_t skipped_pi{0ull};
        std::uint64_t skipped_curves{0ull};
        std::uint64_t skipped_volumes{0ull};
        std::uint64_t unsupported_curves{0ull};
        std::uint64_t emitted_pi_instances{0ull};
        std::uint64_t partitioned_pi_instances{0ull};
        std::uint64_t total_pi_draw_items{0ull};
        std::uint64_t emitted_curves{0ull};
        std::uint64_t logical_curves{0ull};
        std::uint64_t logical_volumes{0ull};

        std::uint64_t non_pi_meshes{0ull};
        std::string non_pi_mesh_sum128;
        std::string non_pi_mesh_xor128;
        std::uint64_t non_pi_curve_prims{0ull};
        std::string non_pi_curve_sum128;
        std::string non_pi_curve_xor128;
        std::uint64_t volume_prims{0ull};
        std::string volume_sum128;
        std::string volume_xor128;
        bool has_curve_chunks{false};
        std::map<std::string, std::uint64_t> curve_strands_by_prim;
        std::map<std::string, std::uint64_t> stored_curve_chunks;
        std::uint64_t top_level_pi_count{0ull};
        std::uint64_t top_level_pi_active{0ull};
        std::string top_level_pi_sum128;
        std::string top_level_pi_xor128;
        std::uint64_t nested_pi_active{0ull};
        std::string nested_pi_sum128;
        std::string nested_pi_xor128;

        std::vector<UsdReconcilePiEntry> pis;
    } manifest;

    // Strict self-contained parser for USD reconciliation manifests.
    std::size_t pos = 0u;
    auto skip_ws = [&]() {
        while (pos < json_src.size() &&
               (json_src[pos] == ' ' || json_src[pos] == '\n' ||
                json_src[pos] == '\r' || json_src[pos] == '\t')) {
            ++pos;
        }
    };
    auto expect_ch = [&](char c) -> bool {
        skip_ws();
        if (pos < json_src.size() && json_src[pos] == c) {
            ++pos;
            return true;
        }
        return false;
    };
    auto parse_str = [&](std::string &out_s) -> bool {
        skip_ws();
        if (pos >= json_src.size() || json_src[pos] != '"') {
            return false;
        }
        ++pos;
        out_s.clear();
        while (pos < json_src.size()) {
            const char c = json_src[pos++];
            if (c == '"') {
                return true;
            }
            if (c == '\\') {
                if (pos >= json_src.size()) return false;
                const char e = json_src[pos++];
                switch (e) {
                    case '"': out_s.push_back('"'); break;
                    case '\\': out_s.push_back('\\'); break;
                    case '/': out_s.push_back('/'); break;
                    case 'n': out_s.push_back('\n'); break;
                    case 'r': out_s.push_back('\r'); break;
                    case 't': out_s.push_back('\t'); break;
                    case 'u':
                        if (pos + 4u > json_src.size()) return false;
                        pos += 4u;
                        out_s.push_back('?');
                        break;
                    default: return false;
                }
            } else {
                out_s.push_back(c);
            }
        }
        return false;
    };
    auto parse_u64 = [&](std::uint64_t &v) -> bool {
        skip_ws();
        const char *begin = json_src.data() + pos;
        const char *end = json_src.data() + json_src.size();
        const auto [p, ec] = std::from_chars(begin, end, v);
        if (ec != std::errc{}) return false;
        pos = static_cast<std::size_t>(p - json_src.data());
        return true;
    };
    auto parse_f64 = [&](double &v) -> bool {
        skip_ws();
        char *endp = nullptr;
        v = std::strtod(json_src.c_str() + pos, &endp);
        if (endp == json_src.c_str() + pos) return false;
        pos = static_cast<std::size_t>(endp - json_src.c_str());
        return true;
    };
    auto parse_bool = [&](bool &b) -> bool {
        skip_ws();
        if (json_src.compare(pos, 4u, "true") == 0) {
            b = true;
            pos += 4u;
            return true;
        }
        if (json_src.compare(pos, 5u, "false") == 0) {
            b = false;
            pos += 5u;
            return true;
        }
        return false;
    };
    auto skip_val = [&](auto &&self_skip) -> bool {
        skip_ws();
        if (pos >= json_src.size()) return false;
        const char c = json_src[pos];
        if (c == '"') {
            std::string tmp;
            return parse_str(tmp);
        }
        if (c == '{') {
            ++pos;
            skip_ws();
            if (pos < json_src.size() && json_src[pos] == '}') {
                ++pos;
                return true;
            }
            while (true) {
                std::string k;
                if (!parse_str(k) || !expect_ch(':') || !self_skip(self_skip)) {
                    return false;
                }
                skip_ws();
                if (pos < json_src.size() && json_src[pos] == ',') {
                    ++pos;
                    continue;
                }
                return expect_ch('}');
            }
        }
        if (c == '[') {
            ++pos;
            skip_ws();
            if (pos < json_src.size() && json_src[pos] == ']') {
                ++pos;
                return true;
            }
            while (true) {
                if (!self_skip(self_skip)) return false;
                skip_ws();
                if (pos < json_src.size() && json_src[pos] == ',') {
                    ++pos;
                    continue;
                }
                return expect_ch(']');
            }
        }
        if (c == 't' || c == 'f') {
            bool b = false;
            return parse_bool(b);
        }
        if (json_src.compare(pos, 4u, "null") == 0) {
            pos += 4u;
            return true;
        }
        double dv = 0.0;
        return parse_f64(dv);
    };

    auto parse_obj = [&](auto &&handler) -> bool {
        if (!expect_ch('{')) return false;
        skip_ws();
        if (pos < json_src.size() && json_src[pos] == '}') {
            ++pos;
            return true;
        }
        while (true) {
            std::string key;
            if (!parse_str(key) || !expect_ch(':')) return false;
            if (!handler(key)) return false;
            skip_ws();
            if (pos < json_src.size() && json_src[pos] == ',') {
                ++pos;
                continue;
            }
            return expect_ch('}');
        }
    };

    const bool parsed_ok = parse_obj([&](const std::string &top_k) -> bool {
        if (top_k == "schema") {
            return parse_str(manifest.schema);
        }
        if (top_k == "options") {
            return parse_obj([&](const std::string &k) -> bool {
                if (k == "include_point_instancers") return parse_bool(manifest.opt_include_pi);
                if (k == "include_curves") return parse_bool(manifest.opt_include_curves);
                if (k == "include_volumes") return parse_bool(manifest.opt_include_volumes);
                if (k == "pi_spatial_batch") return parse_bool(manifest.opt_spatial_batch);
                if (k == "pi_nested_fit_budget") return parse_bool(manifest.opt_nested_fit);
                if (k == "pi_cull_frustum_margin_deg") return parse_f64(manifest.opt_frustum_margin);
                if (k == "pi_max_instances_per_pi") return parse_u64(manifest.opt_max_insts_per_pi);
                if (k == "element_filter") return parse_str(manifest.opt_element_filter);
                if (k == "curves_elements") return parse_str(manifest.opt_curves_elements);
                if (k == "instancers_elements") return parse_str(manifest.opt_instancers_elements);
                return skip_val(skip_val);
            });
        }
        if (top_k == "summary") {
            return parse_obj([&](const std::string &k) -> bool {
                if (k == "renderer_culled_pi_instances") return parse_u64(manifest.renderer_culled);
                if (k == "renderer_capped_pi_instances") return parse_u64(manifest.renderer_capped);
                if (k == "skipped_empty_proto_instances") return parse_u64(manifest.skipped_empty_proto);
                if (k == "skipped_invalid_proto_index_instances") return parse_u64(manifest.skipped_invalid_proto);
                if (k == "geometry_substitutions") return parse_u64(manifest.geometry_substitutions);
                if (k == "skipped_point_instancers") return parse_u64(manifest.skipped_pi);
                if (k == "skipped_curves") return parse_u64(manifest.skipped_curves);
                if (k == "skipped_volumes") return parse_u64(manifest.skipped_volumes);
                if (k == "unsupported_curves") return parse_u64(manifest.unsupported_curves);
                if (k == "emitted_pi_instances") return parse_u64(manifest.emitted_pi_instances);
                if (k == "partitioned_pi_instances") return parse_u64(manifest.partitioned_pi_instances);
                if (k == "total_pi_draw_items") return parse_u64(manifest.total_pi_draw_items);
                if (k == "emitted_curves") return parse_u64(manifest.emitted_curves);
                if (k == "logical_curves") return parse_u64(manifest.logical_curves);
                if (k == "logical_volumes") return parse_u64(manifest.logical_volumes);
                if (k == "non_pi_meshes") return parse_u64(manifest.non_pi_meshes);
                if (k == "non_pi_mesh_sum128") return parse_str(manifest.non_pi_mesh_sum128);
                if (k == "non_pi_mesh_xor128") return parse_str(manifest.non_pi_mesh_xor128);
                if (k == "non_pi_curve_prims") return parse_u64(manifest.non_pi_curve_prims);
                if (k == "non_pi_curve_sum128") return parse_str(manifest.non_pi_curve_sum128);
                if (k == "non_pi_curve_xor128") return parse_str(manifest.non_pi_curve_xor128);
                if (k == "volume_prims") return parse_u64(manifest.volume_prims);
                if (k == "volume_sum128") return parse_str(manifest.volume_sum128);
                if (k == "volume_xor128") return parse_str(manifest.volume_xor128);
                if (k == "top_level_pi_count") return parse_u64(manifest.top_level_pi_count);
                if (k == "top_level_pi_active") return parse_u64(manifest.top_level_pi_active);
                if (k == "top_level_pi_sum128") return parse_str(manifest.top_level_pi_sum128);
                if (k == "top_level_pi_xor128") return parse_str(manifest.top_level_pi_xor128);
                if (k == "nested_pi_active") return parse_u64(manifest.nested_pi_active);
                if (k == "nested_pi_sum128") return parse_str(manifest.nested_pi_sum128);
                if (k == "nested_pi_xor128") return parse_str(manifest.nested_pi_xor128);
                return skip_val(skip_val);
            });
        }
        if (top_k == "curve_chunks_by_prim") {
            if (manifest.has_curve_chunks) return false;
            manifest.has_curve_chunks = true;
            return parse_obj([&](const std::string &path) {
                auto [prim, inserted] = manifest.curve_strands_by_prim.emplace(path, 0ull);
                if (!inserted) return false;
                std::set<std::string> seen_chunks;
                return parse_obj([&](const std::string &gid) {
                    std::uint64_t count{};
                    if (!parse_u64(count) || count == 0ull || !seen_chunks.insert(gid).second) {
                        return false;
                    }
                    const auto [chunk, fresh] = manifest.stored_curve_chunks.emplace(gid, count);
                    if (!fresh && chunk->second != count) return false;
                    prim->second += count;
                    return true;
                });
            });
        }
        if (top_k == "point_instancers") {
            if (!expect_ch('[')) return false;
            skip_ws();
            if (pos < json_src.size() && json_src[pos] == ']') {
                ++pos;
                return true;
            }
            while (true) {
                UsdReconcilePiEntry pe;
                const bool item_ok = parse_obj([&](const std::string &k) -> bool {
                    if (k == "path") return parse_str(pe.path);
                    if (k == "raw_instances") return parse_u64(pe.raw_instances);
                    if (k == "authored_masked") return parse_u64(pe.authored_masked);
                    if (k == "active_depth0") return parse_u64(pe.active_depth0);
                    if (k == "nested_active") return parse_u64(pe.nested_active);
                    if (k == "draw_items") return parse_u64(pe.draw_items);
                    if (k == "renderer_culled") return parse_u64(pe.renderer_culled);
                    if (k == "renderer_capped") return parse_u64(pe.renderer_capped);
                    if (k == "skipped_empty_proto") return parse_u64(pe.skipped_empty_proto);
                    if (k == "skipped_invalid_proto_index") return parse_u64(pe.skipped_invalid_proto_index);
                    if (k == "geometry_substitutions") return parse_u64(pe.geometry_substitutions);
                    if (k == "depth0_sum128") return parse_str(pe.depth0_sum_hex);
                    if (k == "depth0_xor128") return parse_str(pe.depth0_xor_hex);
                    if (k == "nested_sum128") return parse_str(pe.nested_sum_hex);
                    if (k == "nested_xor128") return parse_str(pe.nested_xor_hex);
                    return skip_val(skip_val);
                });
                if (!item_ok) return false;
                manifest.pis.push_back(std::move(pe));
                skip_ws();
                if (pos < json_src.size() && json_src[pos] == ',') {
                    ++pos;
                    continue;
                }
                return expect_ch(']');
            }
        }
        return skip_val(skip_val);
    });

    const bool legacy_curves = manifest.schema == "psycles.usd_reconcile.v1";
    if (!parsed_ok || (!legacy_curves &&
        (manifest.schema != "psycles.usd_reconcile.v2" || !manifest.has_curve_chunks))) {
        return fail("Failed to parse reconcile manifest '" +
                    reconcile_json_path.string() + "'");
    }

    if (manifest.renderer_culled != 0ull) {
        return fail("Nonzero renderer_culled_pi_instances: " +
                    std::to_string(manifest.renderer_culled));
    }
    if (manifest.renderer_capped != 0ull) {
        return fail("Nonzero renderer_capped_pi_instances: " +
                    std::to_string(manifest.renderer_capped));
    }
    if (manifest.skipped_empty_proto != 0ull) {
        return fail("Nonzero skipped_empty_proto_instances: " +
                    std::to_string(manifest.skipped_empty_proto));
    }
    if (manifest.skipped_invalid_proto != 0ull) {
        return fail("Nonzero skipped_invalid_proto_index_instances: " +
                    std::to_string(manifest.skipped_invalid_proto));
    }
    if (manifest.geometry_substitutions != 0ull) {
        return fail("Nonzero geometry_substitutions: " +
                    std::to_string(manifest.geometry_substitutions));
    }
    if (manifest.opt_frustum_margin >= 0.0 || manifest.opt_max_insts_per_pi > 0ull ||
        manifest.opt_spatial_batch || manifest.opt_nested_fit) {
        return fail("Manifest was generated with non-lossless options enabled");
    }
    if (!manifest.opt_include_pi || !manifest.opt_include_curves ||
        !manifest.opt_include_volumes || !manifest.opt_element_filter.empty() ||
        !manifest.opt_curves_elements.empty() || !manifest.opt_instancers_elements.empty()) {
        if (options.include_point_instancers && manifest.skipped_pi != 0ull) {
            return fail("Nonzero skipped_point_instancers: " +
                        std::to_string(manifest.skipped_pi));
        }
        if (options.include_curves &&
            (manifest.skipped_curves != 0ull || manifest.unsupported_curves != 0ull)) {
            return fail("Nonzero skipped/unsupported curves");
        }
        if (options.include_volumes && manifest.skipped_volumes != 0ull) {
            return fail("Nonzero skipped_volumes: " +
                        std::to_string(manifest.skipped_volumes));
        }
    } else if (manifest.skipped_pi != 0ull || manifest.skipped_curves != 0ull ||
               manifest.unsupported_curves != 0ull || manifest.skipped_volumes != 0ull) {
        return fail("Full-scene lossless run skipped PIs, curves, or volumes");
    }
    if (manifest.emitted_pi_instances + manifest.partitioned_pi_instances !=
        manifest.total_pi_draw_items) {
        return fail("Rendered PI draw item mismatch: emitted(" +
                    std::to_string(manifest.emitted_pi_instances) +
                    ") + partitioned(" +
                    std::to_string(manifest.partitioned_pi_instances) +
                    ") != total_pi_draw_items(" +
                    std::to_string(manifest.total_pi_draw_items) + ")");
    }

    const auto stage = pxr::UsdStage::Open(
        usd_path.string(),
        options.load_payloads ? pxr::UsdStage::LoadAll : pxr::UsdStage::LoadNone);
    if (!stage) {
        return fail("OpenUSD failed to open stage '" + usd_path.string() + "'");
    }

    const RenderPurposes purposes{stage};
    const auto filter_tokens = split_filter_tokens(
        manifest.opt_element_filter.empty()
            ? std::string_view{options.element_filter}
            : std::string_view{manifest.opt_element_filter});

    auto has_valid_mesh = [&sample](const pxr::UsdGeomMesh &mesh_prim) -> bool {
        pxr::VtArray<pxr::GfVec3f> points;
        pxr::VtArray<int> counts, indices;
        if (!sample.attribute(mesh_prim.GetPointsAttr(), &points) ||
            points.empty() ||
            !sample.attribute(mesh_prim.GetFaceVertexCountsAttr(), &counts) ||
            !sample.attribute(mesh_prim.GetFaceVertexIndicesAttr(), &indices) ||
            counts.empty() || indices.empty()) {
            return false;
        }
        std::size_t c = 0u;
        for (const int vc : counts) {
            if (vc >= 3 && c + static_cast<std::size_t>(vc) <= indices.size()) {
                return true;
            }
            c += static_cast<std::size_t>(std::max(0, vc));
        }
        return false;
    };

    auto count_valid_curve_strands = [&sample](const pxr::UsdGeomCurves &curves) -> std::uint64_t {
        pxr::VtArray<pxr::GfVec3f> points;
        pxr::VtArray<int> vcounts;
        sample.attribute(curves.GetPointsAttr(), &points);
        sample.attribute(curves.GetCurveVertexCountsAttr(), &vcounts);
        auto widths = read_curve_widths(sample, curves);
        const auto layout = read_curve_layout(sample, curves, vcounts, points.size());
        if (!layout || !prepare_curve_controls(curves, sample, vcounts, points, widths, *layout)) {
            return 0ull;
        }
        const std::size_t min_pts = layout->minimum_points();
        std::size_t pt_cursor = 0u;
        std::uint64_t kept = 0ull;
        for (const int raw_c : vcounts) {
            const std::size_t cnt = static_cast<std::size_t>(std::max(0, raw_c));
            if (pt_cursor + cnt > points.size()) break;
            if (cnt >= min_pts) ++kept;
            pt_cursor += cnt;
        }
        return kept;
    };

    const auto stage_dir = usd_path.parent_path();
    auto volume_has_field = [&](const pxr::UsdPrim &vol_prim) -> bool {
        const pxr::UsdVolVolume usd_vol(vol_prim);
        auto check_fp = [&](const pxr::UsdPrim &fp) -> bool {
            if (!fp) return false;
            pxr::SdfAssetPath asset_path;
            const pxr::UsdVolOpenVDBAsset vdb(fp);
            bool has_file = false;
            if (vdb.GetFilePathAttr() &&
                sample.attribute(vdb.GetFilePathAttr(), &asset_path)) {
                has_file = true;
            } else if (const auto a1 = fp.GetAttribute(pxr::TfToken("inputs:filePath"));
                       a1 && sample.attribute(a1, &asset_path)) {
                has_file = true;
            } else if (const auto a2 = fp.GetAttribute(pxr::TfToken("filePath"));
                       a2 && sample.attribute(a2, &asset_path)) {
                has_file = true;
            }
            if (!has_file) return false;
            const auto disk_p = resolve_asset_disk_path(asset_path, stage_dir);
            return !disk_p.empty() && std::filesystem::exists(disk_p);
        };
        for (const auto &rel : usd_vol.GetPrim().GetRelationships()) {
            const std::string rname = rel.GetName().GetString();
            if (!rname.starts_with("field:")) continue;
            pxr::SdfPathVector tgts;
            rel.GetTargets(&tgts);
            for (const auto &tp : tgts) {
                if (check_fp(stage->GetPrimAtPath(tp))) return true;
            }
        }
        for (const auto &sub : pxr::UsdPrimRange(vol_prim, pxr::UsdTraverseInstanceProxies())) {
            if (sub != vol_prim && sub.IsA<pxr::UsdVolOpenVDBAsset>() && check_fp(sub)) {
                return true;
            }
        }
        return false;
    };

    ReconcileChecksum128 exp_non_pi_meshes;
    ReconcileChecksum128 exp_non_pi_curves;
    ReconcileChecksum128 exp_volumes;
    std::uint64_t exp_non_pi_curve_strands = 0ull;
    std::map<std::string, std::uint64_t> exp_curve_strands_by_prim;
    std::set<pxr::SdfPath> non_pi_curve_sources;
    std::uint64_t min_stored_strands = 0ull;
    std::vector<pxr::UsdPrim> top_pis;

    auto range = pxr::UsdPrimRange::Stage(stage, pxr::UsdTraverseInstanceProxies());
    for (auto it = range.begin(); it != range.end(); ++it) {
        const pxr::UsdPrim prim = *it;
        if (prim.IsPseudoRoot()) continue;
        if (!prim.IsActive()) {
            it.PruneChildren();
            continue;
        }
        if (prim.IsA<pxr::UsdGeomImageable>()) {
            const pxr::UsdGeomImageable img(prim);
            pxr::TfToken tok;
            if (sample.attribute(img.GetVisibilityAttr(), &tok) &&
                tok == pxr::UsdGeomTokens->invisible) {
                it.PruneChildren();
                continue;
            }
        }
        if (!purposes.accepts(it) || !selected_stage_prim(filter_tokens, it)) {
            continue;
        }
        if (prim.IsA<pxr::UsdGeomPointInstancer>()) {
            if (manifest.opt_include_pi) {
                top_pis.push_back(prim);
            }
            it.PruneChildren();
            continue;
        }
        if (prim.IsA<pxr::UsdGeomCurves>()) {
            if (manifest.opt_include_curves) {
                const std::uint64_t kept =
                    count_valid_curve_strands(pxr::UsdGeomCurves(prim));
                if (kept > 0ull) {
                    exp_non_pi_curves.add("curve", prim.GetPath().GetString());
                    exp_non_pi_curve_strands += kept;
                    exp_curve_strands_by_prim.emplace(prim.GetPath().GetString(), kept);
                    // Native instance proxies share topology. Material binding can
                    // require additional stored copies, so this is a lower bound.
                    const auto source = prim.IsInstanceProxy() ? prim.GetPrimInPrototype() : prim;
                    if (non_pi_curve_sources.insert(source.GetPath()).second) min_stored_strands += kept;
                }
            }
            continue;
        }
        if (prim.IsA<pxr::UsdVolVolume>()) {
            if (manifest.opt_include_volumes && volume_has_field(prim)) {
                exp_volumes.add("vol", prim.GetPath().GetString());
            }
            it.PruneChildren();
            continue;
        }
        if (prim.IsA<pxr::UsdGeomMesh>()) {
            if (has_valid_mesh(pxr::UsdGeomMesh(prim))) {
                exp_non_pi_meshes.add("mesh", prim.GetPath().GetString());
            }
            continue;
        }
    }

    struct ExpProtoSummary {
        bool built{false};
        bool non_empty{false};
        std::vector<pxr::UsdPrim> nested_pis;
    };
    struct ExpPiCache {
        bool valid{false};
        std::string path;
        std::uint64_t raw_count{};
        std::uint64_t masked_count{};
        pxr::VtArray<int> proto_indices;
        std::vector<std::int64_t> active_ids;
        std::vector<ExpProtoSummary *> protos;
    };
    std::unordered_map<std::string, ExpProtoSummary> exp_proto_map;
    std::unordered_map<std::string, ExpPiCache> exp_nested_pi_map;

    auto summarize_proto = [&](const pxr::UsdPrim &proto_prim) -> ExpProtoSummary * {
        if (!proto_prim) return nullptr;
        const std::string pkey = proto_prim.GetPath().GetString();
        auto &ps = exp_proto_map[pkey];
        if (ps.built) return &ps;
        ps.built = true;
        if (!proto_prim.IsActive()) return &ps;
        bool has_mesh = false;
        bool has_curve = false;
        auto srange = pxr::UsdPrimRange(proto_prim, pxr::UsdTraverseInstanceProxies());
        for (auto sit = srange.begin(); sit != srange.end(); ++sit) {
            const pxr::UsdPrim p = *sit;
            if (!p.IsActive()) {
                sit.PruneChildren();
                continue;
            }
            if (p != proto_prim && p.IsA<pxr::UsdGeomImageable>()) {
                const pxr::UsdGeomImageable img(p);
                pxr::TfToken tok;
                if (sample.attribute(img.GetVisibilityAttr(), &tok) &&
                    tok == pxr::UsdGeomTokens->invisible) {
                    sit.PruneChildren();
                    continue;
                }
            }
            if (!purposes.accepts(sit)) { continue; }
            if (p != proto_prim && p.IsA<pxr::UsdGeomPointInstancer>()) {
                ps.nested_pis.push_back(p);
                sit.PruneChildren();
                continue;
            }
            if (p.IsA<pxr::UsdGeomCurves>()) {
                if (manifest.opt_include_curves) {
                    const auto kept = count_valid_curve_strands(pxr::UsdGeomCurves(p));
                    if (kept != 0ull) {
                        has_curve = true;
                        if (exp_curve_strands_by_prim.emplace(p.GetPath().GetString(), kept).second) {
                            min_stored_strands += kept;
                        }
                    }
                }
                continue;
            }
            if (p.IsA<pxr::UsdGeomMesh>()) {
                if (has_valid_mesh(pxr::UsdGeomMesh(p))) {
                    has_mesh = true;
                }
            }
        }
        ps.non_empty = has_mesh || has_curve || !ps.nested_pis.empty();
        return &ps;
    };

    auto parse_exp_pi = [&](const pxr::UsdPrim &pi_prim, ExpPiCache &dst) -> bool {
        dst.path = pi_prim.GetPath().GetString();
        const pxr::UsdGeomPointInstancer pi(pi_prim);
        const pxr::UsdTimeCode tc = sample.instancer_time(pi);
        if (!sample.attribute(pi.GetProtoIndicesAttr(), &dst.proto_indices) ||
            dst.proto_indices.empty()) {
            return false;
        }
        pxr::SdfPathVector proto_paths;
        if (!pi.GetPrototypesRel().GetTargets(&proto_paths) || proto_paths.empty()) {
            return false;
        }
        dst.raw_count = dst.proto_indices.size();
        pxr::VtArray<std::int64_t> raw_ids;
        const bool has_ids =
            sample.attribute(pi.GetIdsAttr(), &raw_ids) &&
            raw_ids.size() == dst.proto_indices.size();
        dst.active_ids.resize(dst.proto_indices.size());
        for (std::size_t i = 0u; i < dst.proto_indices.size(); ++i) {
            dst.active_ids[i] = has_ids ? raw_ids[i] : static_cast<std::int64_t>(i);
        }
        const std::vector<bool> mask = pi.ComputeMaskAtTime(tc);
        if (!mask.empty() && mask.size() == dst.proto_indices.size()) {
            std::size_t w = 0u;
            for (std::size_t i = 0u; i < dst.proto_indices.size(); ++i) {
                if (mask[i]) {
                    dst.proto_indices[w] = dst.proto_indices[i];
                    dst.active_ids[w] = dst.active_ids[i];
                    ++w;
                }
            }
            dst.proto_indices.resize(w);
            dst.active_ids.resize(w);
        }
        dst.masked_count = dst.raw_count - dst.proto_indices.size();
        dst.protos.reserve(proto_paths.size());
        for (const auto &pp : proto_paths) {
            dst.protos.push_back(summarize_proto(stage->GetPrimAtPath(pp)));
        }
        dst.valid = true;
        return true;
    };

    ReconcileChecksum128 exp_global_depth0;
    ReconcileChecksum128 exp_global_nested;
    std::string id_scratch;

    std::unordered_map<std::string, UsdReconcilePiEntry> manifest_pi_by_path;
    for (const auto &pe : manifest.pis) {
        manifest_pi_by_path.emplace(pe.path, pe);
    }

    auto verify_pi_rec = [&](auto &&self_v,
                             const pxr::UsdPrim &pi_prim,
                             int depth,
                             std::size_t prefix_len,
                             std::uint64_t &raw_cnt,
                             std::uint64_t &masked_cnt,
                             std::uint64_t &active_d0,
                             std::uint64_t &nested_act,
                             ReconcileChecksum128 &d0_hash,
                             ReconcileChecksum128 &nest_hash) -> bool {
        if (depth > 4) return true;
        ExpPiCache local_e;
        ExpPiCache *ep = &local_e;
        if (depth > 0) {
            auto [it, ins] = exp_nested_pi_map.try_emplace(pi_prim.GetPath().GetString());
            if (ins) {
                parse_exp_pi(pi_prim, it->second);
            }
            ep = &it->second;
        } else {
            parse_exp_pi(pi_prim, local_e);
        }
        if (!ep->valid) {
            return true;
        }
        if (depth == 0) raw_cnt += ep->raw_count;
        masked_cnt += ep->masked_count;
        for (std::size_t i = 0u; i < ep->proto_indices.size(); ++i) {
            const int pidx = ep->proto_indices[i];
            if (pidx < 0 || static_cast<std::size_t>(pidx) >= ep->protos.size()) {
                return fail("Independent USD check found invalid protoIndex in " + ep->path);
            }
            const ExpProtoSummary *ps = ep->protos[static_cast<std::size_t>(pidx)];
            if (ps == nullptr || !ps->non_empty) {
                return fail("Independent USD check found empty prototype in " + ep->path);
            }
            id_scratch.resize(prefix_len);
            if (depth > 0) id_scratch.push_back('/');
            id_scratch.append(ep->path);
            id_scratch.push_back('#');
            char buf[32];
            const auto [p, ec] = std::to_chars(buf, buf + sizeof(buf), ep->active_ids[i]);
            if (ec == std::errc{}) {
                id_scratch.append(buf, static_cast<std::size_t>(p - buf));
            }
            if (depth == 0) {
                ++active_d0;
                d0_hash.add("pi0", id_scratch);
                exp_global_depth0.add("pi0", id_scratch);
            } else {
                ++nested_act;
                nest_hash.add("piN", id_scratch);
                exp_global_nested.add("piN", id_scratch);
            }
            const std::size_t sub_prefix = id_scratch.size();
            for (const auto &np : ps->nested_pis) {
                if (!self_v(self_v, np, depth + 1, sub_prefix,
                            raw_cnt, masked_cnt, active_d0, nested_act,
                            d0_hash, nest_hash)) {
                    return false;
                }
                id_scratch.resize(sub_prefix);
            }
        }
        return true;
    };

    for (const auto &pi_prim : top_pis) {
        const std::string pip = pi_prim.GetPath().GetString();
        const auto mit = manifest_pi_by_path.find(pip);
        if (mit == manifest_pi_by_path.end()) {
            return fail("Missing top-level PointInstancer in manifest: " + pip);
        }
        std::uint64_t raw_c = 0ull, masked_c = 0ull, act_d0 = 0ull, nest_a = 0ull;
        ReconcileChecksum128 d0_h, n_h;
        id_scratch.clear();
        if (!verify_pi_rec(verify_pi_rec, pi_prim, 0, 0u,
                           raw_c, masked_c, act_d0, nest_a, d0_h, n_h)) {
            return false;
        }
        const auto &rec = mit->second;
        if (rec.raw_instances != raw_c || rec.authored_masked != masked_c ||
            rec.active_depth0 != act_d0 || rec.nested_active != nest_a ||
            rec.depth0_sum_hex != d0_h.sum_hex() ||
            rec.depth0_xor_hex != d0_h.xor_hex() ||
            rec.nested_sum_hex != n_h.sum_hex() ||
            rec.nested_xor_hex != n_h.xor_hex()) {
            return fail("PI mismatch for " + pip + ": expected raw=" +
                        std::to_string(raw_c) + " masked=" + std::to_string(masked_c) +
                        " active0=" + std::to_string(act_d0) + " nested=" + std::to_string(nest_a) +
                        " sum0=" + d0_h.sum_hex() + " sumN=" + n_h.sum_hex() +
                        " vs manifest raw=" + std::to_string(rec.raw_instances) +
                        " masked=" + std::to_string(rec.authored_masked) +
                        " active0=" + std::to_string(rec.active_depth0) +
                        " nested=" + std::to_string(rec.nested_active) +
                        " sum0=" + rec.depth0_sum_hex + " sumN=" + rec.nested_sum_hex);
        }
    }

    if (manifest.top_level_pi_count != top_pis.size() ||
        manifest.pis.size() != top_pis.size()) {
        return fail("Top-level PI count mismatch: expected " +
                    std::to_string(top_pis.size()) + " got " +
                    std::to_string(manifest.top_level_pi_count));
    }
    if (manifest.non_pi_meshes != exp_non_pi_meshes.count ||
        manifest.non_pi_mesh_sum128 != exp_non_pi_meshes.sum_hex() ||
        manifest.non_pi_mesh_xor128 != exp_non_pi_meshes.xor_hex()) {
        return fail("Non-PI mesh mismatch: expected " +
                    std::to_string(exp_non_pi_meshes.count) + " sum=" +
                    exp_non_pi_meshes.sum_hex() + " vs manifest " +
                    std::to_string(manifest.non_pi_meshes) + " sum=" +
                    manifest.non_pi_mesh_sum128);
    }
    if (manifest.non_pi_curve_prims != exp_non_pi_curves.count ||
        manifest.non_pi_curve_sum128 != exp_non_pi_curves.sum_hex() ||
        manifest.non_pi_curve_xor128 != exp_non_pi_curves.xor_hex()) {
        return fail("Non-PI curve prim mismatch: expected " +
                    std::to_string(exp_non_pi_curves.count) + " vs manifest " +
                    std::to_string(manifest.non_pi_curve_prims));
    }
    if (manifest.volume_prims != exp_volumes.count ||
        manifest.volume_sum128 != exp_volumes.sum_hex() ||
        manifest.volume_xor128 != exp_volumes.xor_hex()) {
        return fail("Volume prim mismatch: expected " +
                    std::to_string(exp_volumes.count) + " vs manifest " +
                    std::to_string(manifest.volume_prims));
    }
    if (manifest.top_level_pi_active != exp_global_depth0.count ||
        manifest.top_level_pi_sum128 != exp_global_depth0.sum_hex() ||
        manifest.top_level_pi_xor128 != exp_global_depth0.xor_hex()) {
        return fail("Global depth-0 PI mismatch");
    }
    if (manifest.nested_pi_active != exp_global_nested.count ||
        manifest.nested_pi_sum128 != exp_global_nested.sum_hex() ||
        manifest.nested_pi_xor128 != exp_global_nested.xor_hex()) {
        return fail("Global nested PI mismatch");
    }
    if (legacy_curves) {
        if (manifest.emitted_curves < min_stored_strands) {
            return fail("Stored curve strands below the distinct USD geometry minimum: expected at least " +
                        std::to_string(min_stored_strands) + ", got " + std::to_string(manifest.emitted_curves));
        }
        if (diagnostic && manifest.opt_include_curves) {
            *diagnostic = "Legacy v1 curve evidence: stored strands=" + std::to_string(manifest.emitted_curves) +
                          ", distinct USD geometry minimum=" + std::to_string(min_stored_strands) +
                          ", composed non-PI strand occurrences=" + std::to_string(exp_non_pi_curve_strands) +
                          ". Per-attachment strand counts are unavailable in this schema.";
        }
    } else {
        for (const auto &[path, expected] : exp_curve_strands_by_prim) {
            const auto it = manifest.curve_strands_by_prim.find(path);
            const auto rendered = it == manifest.curve_strands_by_prim.end() ? 0ull : it->second;
            if (rendered != expected) {
                return fail("Curve strand mismatch at " + path + ": expected " +
                            std::to_string(expected) + ", got " + std::to_string(rendered));
            }
        }
        if (manifest.curve_strands_by_prim.size() != exp_curve_strands_by_prim.size()) {
            return fail("Manifest contains unexpected curve prims");
        }
        std::uint64_t stored = 0ull;
        for (const auto &chunk : manifest.stored_curve_chunks) stored += chunk.second;
        if (manifest.emitted_curves != stored) {
            return fail("Stored curve strand mismatch: expected " + std::to_string(stored) +
                        ", got " + std::to_string(manifest.emitted_curves));
        }
        if (diagnostic && manifest.opt_include_curves) {
            *diagnostic = "Verified curve strands per prim: " + std::to_string(exp_curve_strands_by_prim.size()) +
                          " paths, " + std::to_string(exp_non_pi_curve_strands) +
                          " composed non-PI strand occurrences, " + std::to_string(stored) + " stored strands.";
        }
    }
    return true;
#endif
}

bool inspect_ptex_file(
    const std::filesystem::path &ptex_path,
    std::ostream &out,
    std::string *error) {
#ifndef PSYCLES_HAS_PTEX
    (void)ptex_path;
    (void)out;
    if (error != nullptr) {
        *error = "Ptex support was not enabled at build time";
    }
    return false;
#else
    if (is_apple_double(ptex_path)) {
        if (error != nullptr) {
            *error = "Refusing AppleDouble metadata file '" + ptex_path.string() + "'";
        }
        return false;
    }
    if (!std::filesystem::exists(ptex_path)) {
        if (error != nullptr) {
            *error = "Ptex file does not exist: '" + ptex_path.string() + "'";
        }
        return false;
    }
    Ptex::String ptex_err;
    Ptex::PtexPtr<Ptex::PtexTexture> tex(
        Ptex::PtexTexture::open(ptex_path.string().c_str(), ptex_err, false));
    if (!tex) {
        if (error != nullptr) {
            *error = ptex_err.c_str();
        }
        return false;
    }
    const auto info = tex->getInfo();
    int max_u = 0, max_v = 0;
    int const_faces = 0;
    std::vector<float> pix_buf(static_cast<std::size_t>(std::max(info.numChannels, 1)), 0.0f);
    double c0_sum = 0.0;
    float c0_min = std::numeric_limits<float>::infinity();
    float c0_max = -std::numeric_limits<float>::infinity();
    std::uint64_t sample_count = 0u;
    std::uint64_t total_texels = 0u;
    for (int f = 0; f < info.numFaces; ++f) {
        const auto &fi = tex->getFaceInfo(f);
        const int ures = fi.res.u();
        const int vres = fi.res.v();
        max_u = std::max(max_u, ures);
        max_v = std::max(max_v, vres);
        if (fi.isConstant()) {
            ++const_faces;
            ++total_texels;
        } else {
            total_texels += static_cast<std::uint64_t>(ures) * static_cast<std::uint64_t>(vres);
        }
        if (f < 256 && info.numChannels > 0) {
            const int su = fi.isConstant() ? 1 : std::min(ures, 4);
            const int sv = fi.isConstant() ? 1 : std::min(vres, 4);
            for (int y = 0; y < sv; ++y) {
                for (int x = 0; x < su; ++x) {
                    const int px = fi.isConstant() ? 0 : (x * ures) / su;
                    const int py = fi.isConstant() ? 0 : (y * vres) / sv;
                    tex->getPixel(f, px, py, pix_buf.data(), 0, std::min(info.numChannels, 1));
                    const float val = pix_buf[0];
                    if (std::isfinite(val)) {
                        c0_sum += val;
                        c0_min = std::min(c0_min, val);
                        c0_max = std::max(c0_max, val);
                        ++sample_count;
                    }
                }
            }
        }
    }
    const double c0_mean = sample_count > 0 ? (c0_sum / static_cast<double>(sample_count)) : 0.0;
    out << "Ptex Inspect: " << ptex_path.string()
        << " meshType=" << Ptex::MeshTypeName(info.meshType)
        << " dataType=" << Ptex::DataTypeName(info.dataType)
        << " channels=" << info.numChannels
        << " alpha=" << info.alphaChannel
        << " faces=" << info.numFaces
        << " constFaces=" << const_faces
        << " maxRes=" << max_u << "x" << max_v
        << " totalTexels=" << total_texels
        << " mipmaps=" << (tex->hasMipMaps() ? "yes" : "no")
        << " ch0Range=[" << c0_min << ", " << c0_max << "]"
        << " ch0Mean=" << c0_mean << '\n';
    return true;
#endif
}

UsdDeltaUpdate UsdSceneSession::advance_frame(
    double time_code,
    contract::CompiledScene *compiled) {
    UsdDeltaUpdate res;
#ifndef PSYCLES_HAS_OPENUSD
    (void)time_code;
    (void)compiled;
    res.diagnostics.push_back("OpenUSD support is required for UsdSceneSession::advance_frame");
    return res;
#else
    if (!_retained_openusd) {
        res.diagnostics.push_back(
            "UsdSceneSession::advance_frame requires loading with retain_stage_for_animation=true");
        return res;
    }
    const auto retained = std::static_pointer_cast<const RetainedOpenUsdStage>(_retained_openusd);
    if (!retained || !retained->stage) {
        res.diagnostics.push_back("Retained OpenUSD stage is missing");
        return res;
    }

    const UsdSample sample{time_code};
    pxr::UsdGeomXformCache xform_cache{pxr::UsdTimeCode(time_code)};
    const auto &snap0 = _database.snapshot();

    contract::SceneDelta inst_delta;
    for (const auto &entry : retained->animated_instances) {
        const auto it = snap0.instances.find(entry.id);
        if (it == snap0.instances.end()) {
            continue;
        }
        const pxr::UsdPrim prim = retained->stage->GetPrimAtPath(entry.prim_path);
        if (!prim || !prim.IsActive()) {
            continue;
        }
        const Mat4f world_usd = mat4d_to_core_mat4f(sample.world(xform_cache, prim));
        const Mat4f world_core = usd_transform_to_core(retained->space, world_usd);
        if (world_core.elements != it->second.transform.elements) {
            auto updated = it->second;
            updated.transform = world_core;
            inst_delta.emplace<contract::UpsertInstance>(entry.id, std::move(updated));
        }
    }

    contract::SceneDelta light_delta;
    for (const auto &entry : retained->animated_lights) {
        const auto it = snap0.lights.find(entry.id);
        if (it == snap0.lights.end()) {
            continue;
        }
        const pxr::UsdPrim prim = retained->stage->GetPrimAtPath(entry.prim_path);
        if (!prim || !prim.IsActive()) {
            continue;
        }
        const auto opt_light = evaluate_usd_analytic_light(
            sample, xform_cache, prim, retained->space, retained->options,
            retained->ray_visibility, entry.is_caustics_light, entry.photon_only,
            &res.diagnostics);
        if (opt_light && !light_desc_equal(*opt_light, it->second)) {
            light_delta.emplace<contract::UpsertLight>(entry.id, *opt_light);
        }
    }

    contract::SceneDelta cam_delta;
    for (const auto &[cam_path, cid] : retained->cameras) {
        const auto it = snap0.cameras.find(cid);
        if (it == snap0.cameras.end()) {
            continue;
        }
        const pxr::UsdPrim prim = retained->stage->GetPrimAtPath(cam_path);
        if (!prim || !prim.IsActive()) {
            continue;
        }
        auto cam = evaluate_usd_camera_desc(
            sample, xform_cache, prim, retained->space, retained->options,
            retained->effective_enable_dof, &res.diagnostics);
        if (!cam) { return res; }
        if (!camera_desc_equal(*cam, it->second)) {
            cam_delta.emplace<contract::UpsertCamera>(cid, std::move(*cam));
        }
    }

    if (inst_delta.commands.empty() && light_delta.commands.empty() && cam_delta.commands.empty()) {
        res.committed = true;
        if (compiled != nullptr) {
            res.compiled_result = contract::SceneUpdateResult{
                .updated = false,
                .new_revision = snap0.revision};
        }
        return res;
    }

    bool first_sub = true;
    contract::SceneUpdateResult merged_cu;
    bool has_cu = false;
    auto apply_sub = [&](contract::SceneDelta &sub) -> bool {
        if (sub.commands.empty()) {
            return true;
        }
        const auto &cur_snap = _database.snapshot();
        sub.base_revision = cur_snap.revision;
        if (first_sub) {
            res.delta.base_revision = cur_snap.revision;
            first_sub = false;
        }
        const auto applied = _database.apply(sub);
        res.changes |= applied.changes;
        for (const auto &d : applied.diagnostics) {
            res.diagnostics.push_back(d.message);
        }
        if (!applied.committed) {
            res.committed = false;
            return false;
        }
        res.committed = true;
        if (compiled != nullptr) {
            const auto cu = compiled->apply_delta(
                _database.snapshot(), sub, applied.changes);
            has_cu = true;
            merged_cu.updated |= cu.updated;
            merged_cu.requires_session_reset |= cu.requires_session_reset;
            merged_cu.blas_rebuilt |= cu.blas_rebuilt;
            merged_cu.tlas_rebuilt |= cu.tlas_rebuilt;
            merged_cu.lights_rebuilt |= cu.lights_rebuilt;
            merged_cu.materials_rebuilt |= cu.materials_rebuilt;
            merged_cu.runtime_parameters_updated |= cu.runtime_parameters_updated;
            merged_cu.applied_changes |= cu.applied_changes;
            merged_cu.new_revision = cu.new_revision;
            merged_cu.diagnostics.insert(
                merged_cu.diagnostics.end(),
                cu.diagnostics.begin(),
                cu.diagnostics.end());
        }
        res.delta.commands.insert(
            res.delta.commands.end(),
            std::make_move_iterator(sub.commands.begin()),
            std::make_move_iterator(sub.commands.end()));
        return true;
    };
    if (!apply_sub(inst_delta) || !apply_sub(light_delta) || !apply_sub(cam_delta)) {
        if (has_cu) {
            res.compiled_result = std::move(merged_cu);
        }
        return res;
    }
    if (has_cu) {
        res.compiled_result = std::move(merged_cu);
    }
    return res;
#endif
}

}// namespace psycles::frontend_usd
