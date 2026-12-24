#pragma once

#include "adaptive_subdivision.h"
#include "openvdb_dense_reader.h"
#include "basis_curves.h"

#include <psycles/bridge/usd/import/scene_loader.h>

#include <psycles/compiler/graph/core_nodes.h>
#include <psycles/compiler/graph/direct_material_builder.h>
#include <psycles/compiler/graph/usd_material_frontend.h>
#include <psycles/scene/shader_graph.h>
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
#include "camera_optics.h"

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
#include "light_links.h"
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

#ifdef PSYCLES_HAS_OPENUSD

namespace psycles::adapter::usd::stage_detail {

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
[[nodiscard]] bool is_apple_double(const std::filesystem::path &p) noexcept;

[[nodiscard]] std::string to_lower_ascii(std::string_view sv);

[[nodiscard]] Mat4f mat4d_to_core_mat4f(const pxr::GfMatrix4d &gf) noexcept;

[[nodiscard]] Vec3f transform_point_mat4(
    const Mat4f &m,
    const Vec3f &p) noexcept;

[[nodiscard]] float mat3_determinant_mat4(const Mat4f &m) noexcept;

[[nodiscard]] std::array<float, 9u> normal_matrix_3x3(const Mat4f &m) noexcept;

[[nodiscard]] Vec3f transform_normal_3x3(
    const std::array<float, 9u> &nmat,
    const Vec3f &n) noexcept;

[[nodiscard]] Vec3f compute_flat_tri_normal(
    const Vec3f &p0,
    const Vec3f &p1,
    const Vec3f &p2) noexcept;

// Only unbound Gprims consume these display primvars. When one source in
// a merge has a color layer the destination needs one value per corner,
// including earlier faces that do not read it.
inline constexpr const char *display_layer = "displayColor";
inline constexpr Vec4f default_display{0.5f, 0.5f, 0.5f, 1.f};
void append_corner_layers(TriangleMeshDesc &dst, const TriangleMeshDesc &src, bool flip = false);

void append_transformed_mesh(
    const contract::TriangleMeshDesc &src,
    const Mat4f &xf,
    contract::TriangleMeshDesc &dst,
    std::map<contract::MaterialId, std::uint32_t> &slot_lookup,
    Vec3f *bbox_min = nullptr,
    Vec3f *bbox_max = nullptr);

[[nodiscard]] Vec3f extract_euler_xyz_from_mat4(const Mat4f &m) noexcept;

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
                                  bool adaptive);

[[nodiscard]] std::vector<Vec2f> expand_mesh_uv(const MeshUV &uv, std::size_t point_count,
                                                std::span<const int> counts,
                                                std::span<const int> corners);

[[nodiscard]] MeshUV read_default_mesh_uv(const UsdSample &sample,
                                          const pxr::UsdGeomPrimvarsAPI &api,
                                          bool adaptive);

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
[[nodiscard]] std::optional<basis_curves::Layout> read_curve_layout(
    const UsdSample &sample, const pxr::UsdGeomCurves &curves,
    const pxr::VtArray<int> &counts, std::size_t points);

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
                                            const pxr::UsdGeomCurves &curves);

// UsdGeomCurves defines oriented widths through normals, including an
// indexed primvars:normals opinion. Expand only the declared domain. A
// constant zero vector is common on exported guides and defines no frame.
using CurveNormals = pxr::VtArray<pxr::GfVec3f>;
[[nodiscard]] bool read_curve_normals(const UsdSample &sample,
    const pxr::UsdGeomCurves &curves, const pxr::VtArray<int> &counts,
    std::size_t points, std::size_t varying, CurveNormals &out, bool &linear,
    std::vector<std::string> &diagnostics);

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
    std::vector<std::string> &diagnostics);

[[nodiscard]] bool prepare_cubic_nurbs(
    const pxr::UsdGeomNurbsCurves &nurbs, const UsdSample &sample,
    pxr::VtArray<int> &counts, pxr::VtArray<pxr::GfVec3f> &points,
    CurveWidths &diameters, std::vector<CurveUvSource> *layers, CurveNormals *normals);

[[nodiscard]] bool prepare_curve_controls(
    const pxr::UsdGeomCurves &curves, const UsdSample &sample,
    pxr::VtArray<int> &counts, pxr::VtArray<pxr::GfVec3f> &points, CurveWidths &widths,
    const basis_curves::Layout &layout, std::vector<CurveUvSource> *layers = nullptr,
    CurveNormals *normals = nullptr);

[[nodiscard]] contract::CameraModelDesc authored_camera_model(
    const UsdSample &sample, const pxr::UsdPrim &prim,
    contract::CameraProjection projection, float focal, float film_radius,
    std::vector<std::string> &diagnostics);

void apply_usd_lux_color_temperature(
    const UsdSample &sample,
    const pxr::UsdPrim &prim,
    const pxr::UsdLuxLightAPI &lapi,
    pxr::GfVec3f &col);

[[nodiscard]] bool read_shaping_cone(
    const UsdSample &sample,
    const pxr::UsdPrim &prim,
    float &half_angle_deg,
    float &softness);

[[nodiscard]] bool set_compound_lens(
    const UsdSample &sample, const pxr::UsdPrim &prim, const UsdStageSpace &space,
    float gate_width, float gate_height, float focus, contract::CameraDesc &camera,
    std::vector<std::string> &diagnostics);

[[nodiscard]] std::optional<contract::CameraDesc> evaluate_usd_camera_desc(
    const UsdSample &sample,
    pxr::UsdGeomXformCache &xform_cache,
    const pxr::UsdPrim &prim,
    const UsdStageSpace &space,
    const UsdLoadOptions &options,
    bool effective_enable_dof,
    std::vector<std::string> *diagnostics);

[[nodiscard]] bool camera_desc_equal(
    const contract::CameraDesc &a,
    const contract::CameraDesc &b) noexcept;

[[nodiscard]] bool world_transform_might_be_time_varying(pxr::UsdPrim cur);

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
[[nodiscard]] std::optional<bool> light_bool_opinion(
    const UsdSample &sample, const pxr::UsdPrim &prim,
    const pxr::TfToken &input, const pxr::TfToken &legacy);

[[nodiscard]] std::optional<bool> render_light_geometry(
    const UsdSample &sample, const pxr::UsdPrim &prim);

[[nodiscard]] std::optional<contract::LightDesc> evaluate_usd_analytic_light(
    const UsdSample &sample,
    pxr::UsdGeomXformCache &xform_cache,
    const pxr::UsdPrim &prim,
    const UsdStageSpace &space,
    const UsdLoadOptions &options,
    detail::RayVisibilityResolver &ray_visibility,
    bool is_caustics_light,
    bool photon_only,
    std::vector<std::string> *diagnostics);

[[nodiscard]] bool light_desc_equal(
    const contract::LightDesc &a,
    const contract::LightDesc &b) noexcept;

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
void hash_partition_record(ReconcileChecksum128 &digest, const contract::PartitionedInstanceRecord &r,
                           const contract::PartitionedInstanceTemplate &tpl) noexcept;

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
[[nodiscard]] std::string escape_json_str(std::string_view sv);

[[nodiscard]] const pxr::TfToken &material_binding_purpose(UsdMaterialPurpose purpose);

[[nodiscard]] std::filesystem::path resolve_asset_disk_path(
    const pxr::SdfAssetPath &asset,
    const std::filesystem::path &stage_dir);

[[nodiscard]] std::string normalize_udim_token(std::string path);

[[nodiscard]] std::filesystem::path resolve_shader_asset(
    const pxr::SdfAssetPath &asset, const pxr::UsdAttribute &attr,
    const UsdSample &sample, const std::filesystem::path &stage_dir);

[[nodiscard]] std::optional<UsdShaderValue> vt_to_usd_shader_value(
    const pxr::VtValue &val,
    const pxr::UsdAttribute &source, const UsdSample &sample,
    const std::filesystem::path &stage_dir);

[[nodiscard]] std::string signature_of_value(const UsdShaderValue &val);

struct LoadedEnvPreview {
    std::uint32_t width{};
    std::uint32_t height{};
    std::vector<Vec3f> pixels;
};
[[nodiscard]] float srgb_to_linear_channel(float c) noexcept;

#ifdef PSYCLES_USD_HAS_OIIO
[[nodiscard]] inline auto open_stage_image(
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
    LoadedEnvPreview *env_preview_out = nullptr);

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
    std::string_view spec);

[[nodiscard]] bool element_tokens_allow_prim(
    const std::vector<std::string> &filter_tokens,
    const pxr::UsdPrim &prim);

[[nodiscard]] bool is_dome_light(const pxr::UsdPrim &prim);

[[nodiscard]] bool selected_stage_prim(
    const std::vector<std::string> &filter_tokens,
    pxr::UsdPrimRange::iterator &it);

[[nodiscard]] bool invert_mat4(const Mat4f &m, Mat4f &out_inv) noexcept;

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
[[nodiscard]] std::string canonical_material_signature(const MaterialDesc &mat);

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
[[nodiscard]] std::string trim_ascii(std::string_view sv);

[[nodiscard]] std::string canonical_mdl_shader_id(
    std::string_view asset_or_name,
    std::string_view sub_id);

[[nodiscard]] bool is_supported_mdl_shader_id(std::string_view sid) noexcept;

[[nodiscard]] bool parse_mdl_number(std::string_view tok, float &out_val);

[[nodiscard]] std::size_t mdl_wrapper_assignment(
    std::string_view text, std::string_view name);

[[nodiscard]] bool parse_mdl_wrapper_file(
    const std::filesystem::path &mdl_path, std::string_view sub_id,
    MdlWrapperParsed &parsed_out);

[[nodiscard]] std::string decode_xml_entities(std::string_view sv);

[[nodiscard]] std::optional<UsdShaderValue> parse_mtlx_typed_value(
    std::string_view type,
    std::string_view val_raw,
    const std::filesystem::path &mtlx_dir);

[[nodiscard]] bool is_supported_mdl_value_shader_id(std::string_view sid) noexcept;

[[nodiscard]] bool is_supported_mtlx_or_usd_shader(std::string_view sid) noexcept;

[[nodiscard]] bool parse_mtlx_file(
    const std::filesystem::path &mtlx_path,
    std::string_view preferred_mat_name,
    UsdShaderNetwork &net,
    std::set<std::string> &unknown_shaders);

[[nodiscard]] bool recover_empty_preview_inputs(
    UsdShaderNetwork &net,
    const pxr::UsdStageRefPtr &stage,
    const UsdSample &sample,
    std::vector<std::string> &diagnostics);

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
    UsdMaterialPurpose material_purpose = UsdMaterialPurpose::all);

[[nodiscard]] PtexDisplacementSpec extract_displacement_spec_from_network(
    const UsdShaderNetwork &net,
    const std::filesystem::path &stage_dir);

} // namespace psycles::adapter::usd::stage_detail

#endif // PSYCLES_HAS_OPENUSD
