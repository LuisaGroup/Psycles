#include "../src/luisa/residency/path_tracer_attribute_residency.h"
#include "../src/luisa/path_tracer_internal.h"
#include "../src/luisa/path_tracer_tangent_space.h"

#include <cmath>
#include <cstdlib>
#include <iostream>
#include <string_view>

namespace {

using psycles::luisa_backend::detail::AttributeUpload;
using psycles::luisa_backend::detail::GeometryUpload;
using psycles::luisa_backend::detail::UvTangentLayerUpload;
using psycles::luisa_backend::detail::attribute_domain_corner;
using psycles::luisa_backend::detail::geometry_uv_corner;
using psycles::luisa_backend::detail::initialize_cycles_undisplaced_tangent_space;
using psycles::luisa_backend::detail::recompute_cycles_tangent_space;

void require(bool condition, std::string_view message) {
    if (!condition) {
        std::cerr << "FAILED: " << message << '\n';
        std::exit(EXIT_FAILURE);
    }
}

[[nodiscard]] bool near_equal(float lhs, float rhs) noexcept {
    return std::abs(lhs - rhs) <= 2.0e-5f;
}

void require_unit_sign(float value, std::string_view message) {
    require(std::isfinite(value) && near_equal(std::abs(value), 1.0f), message);
}

[[nodiscard]] GeometryUpload make_triangle() {
    GeometryUpload upload;
    upload.attribute_domains = geometry_uv_corner;
    upload.default_uv_available = true;
    upload.positions = {
        luisa::make_float3(0.0f, 0.0f, 0.0f),
        luisa::make_float3(1.0f, 0.0f, 0.0f),
        luisa::make_float3(0.0f, 1.0f, 0.0f)};
    upload.normals = {
        luisa::make_float3(0.0f, 0.0f, 1.0f),
        luisa::make_float3(0.0f, 0.0f, 1.0f),
        luisa::make_float3(0.0f, 0.0f, 1.0f)};
    upload.uv = {
        luisa::make_float2(0.0f, 0.0f),
        luisa::make_float2(1.0f, 0.0f),
        luisa::make_float2(0.0f, 1.0f)};
    upload.triangles.emplace_back(
        luisa::compute::Triangle{0u, 1u, 2u});
    upload.triangle_smooth = {0u};

    AttributeUpload named_uv;
    named_uv.id = psycles::contract::uv_attribute_id("MappedUV");
    named_uv.domain = attribute_domain_corner;
    named_uv.values = {
        luisa::make_float4(0.0f, 0.0f, 0.0f, 0.0f),
        luisa::make_float4(1.0f, 0.0f, 0.0f, 0.0f),
        luisa::make_float4(0.0f, 1.0f, 0.0f, 0.0f)};
    upload.attributes.emplace_back(std::move(named_uv));

    AttributeUpload current;
    current.id = psycles::contract::uv_tangent_attribute_id("MappedUV");
    current.domain = attribute_domain_corner;
    upload.attributes.emplace_back(std::move(current));

    AttributeUpload original;
    original.id =
        psycles::contract::uv_undisplaced_tangent_attribute_id("MappedUV");
    original.domain = attribute_domain_corner;
    upload.attributes.emplace_back(std::move(original));
    upload.uv_tangent_layers.emplace_back(UvTangentLayerUpload{
        .uv_attribute_index = 0u,
        .tangent_attribute_index = 1u,
        .undisplaced_tangent_attribute_index = 2u});
    return upload;
}

void test_current_and_original_frames_are_distinct() {
    auto upload = make_triangle();
    recompute_cycles_tangent_space(upload);
    initialize_cycles_undisplaced_tangent_space(upload);
    upload.undisplaced_uv_tangents = upload.uv_tangents;

    require(upload.uv_tangents.size() == 3u,
            "standard MikkTSpace output is not corner-domain");
    require(upload.attributes[1u].values.size() == 3u &&
                upload.attributes[2u].values.size() == 3u,
            "named current/original tangent attributes were not generated");
    for (std::size_t corner = 0u; corner < 3u; ++corner) {
        const auto standard = upload.uv_tangents[corner];
        const auto named = upload.attributes[1u].values[corner];
        const auto original = upload.attributes[2u].values[corner];
        require(near_equal(standard.x, 1.0f) && near_equal(standard.y, 0.0f) &&
                    near_equal(standard.z, 0.0f),
                "planar standard tangent differs from Cycles MikkTSpace");
        require(near_equal(named.x, standard.x) && near_equal(named.y, standard.y) &&
                    near_equal(named.z, standard.z) && near_equal(named.w, standard.w),
                "named UV tangent did not use the standard Mikk algorithm");
        require(near_equal(original.x, named.x) && near_equal(original.y, named.y) &&
                    near_equal(original.z, named.z) && near_equal(original.w, named.w),
                "ORIGINAL tangent was not initialized from the initial frame");
        require_unit_sign(standard.w, "standard tangent sign is invalid");
    }

    // A real vertex displacement changes dP/du. Cycles regenerates the
    // current Mikk frame from the deformed mesh while ORIGINAL remains an
    // immutable attribute of the pre-displacement mesh.
    upload.positions[1u].z = 1.0f;
    recompute_cycles_tangent_space(upload);

    for (std::size_t corner = 0u; corner < 3u; ++corner) {
        const auto current = upload.uv_tangents[corner];
        const auto standard_original = upload.undisplaced_uv_tangents[corner];
        const auto named_current = upload.attributes[1u].values[corner];
        const auto named_original = upload.attributes[2u].values[corner];
        require(current.z > 0.6f && current.x > 0.6f,
                "post-displacement standard tangent was not regenerated");
        require(near_equal(standard_original.x, 1.0f) &&
                    near_equal(standard_original.z, 0.0f),
                "standard ORIGINAL tangent mutated with displaced geometry");
        require(named_current.z > 0.6f && named_current.x > 0.6f,
                "named DISPLACED tangent was not regenerated");
        require(near_equal(named_original.x, 1.0f) &&
                    near_equal(named_original.z, 0.0f),
                "named ORIGINAL tangent mutated with displaced geometry");
        require_unit_sign(current.w, "displaced tangent sign is invalid");
        require_unit_sign(named_current.w,
                          "named displaced tangent sign is invalid");
    }
}

void test_uv_only_named_tangent_upload() {
    using namespace psycles::contract;
    using namespace psycles::luisa_backend::detail;
    namespace abi = psycles::compiler::cycles_svm;

    constexpr GeometryId geometry_id{4u};
    constexpr MaterialId material_id{5u};
    SceneSnapshot scene;
    auto &mesh = scene.geometries[geometry_id];
    mesh.material_slots = {material_id};
    mesh.triangles = {{0u, 1u, 2u}};
    // Active UV faces +X. The requested non-default UV reverses U on
    // another UDIM tile. It has no precomputed tangent input.
    mesh.uv_layers["active"].values = {{0.f, 0.f}, {1.f, 0.f}, {0.f, 1.f}};
    mesh.uv_layers["ignored"].values = mesh.uv_layers.at("active").values;
    auto &uv = mesh.uv_layers["normalUV"];
    uv.domain = MeshAttributeDomain::corner;
    uv.values = {{3.f, 1.f}, {2.f, 1.f}, {3.f, 2.f}};

    abi::CompiledShaderTable shaders;
    shaders.named_attributes = {
        {"active", 100u}, {"normalUV.undisplaced_tangent", 101u},
        {"normalUV.undisplaced_tangent_sign", 102u}, {"normalUV.tangent_sign", 103u}};
    for (bool current_requested : {false, true}) {
        shaders.shader_attribute_ids_used = {{100u, 101u, 102u}};
        if (current_requested) {
            shaders.shader_attribute_ids_used = {{100u, 101u, 102u, 103u}};
        }
        shaders.shader_node_types_used.resize(1u);
        shaders.shader_node_types_used[0u][abi::NODE_NORMAL_MAP] = true;
        shaders.shader_attribute_ids_in_request_order = shaders.shader_attribute_ids_used;
        const auto plan = build_scene_attribute_residency_plan(
            scene, shaders, {{material_id, 0u}});
        const auto &residency = plan.geometry(geometry_id);
        const auto outputs = current_requested ? 2u : 1u;
        require(plan.resident_binding_count == 2u + outputs &&
                    plan.source_binding_count == 3u + outputs &&
                    plan.resident_device_bytes == (2u + outputs) * 3u * 16u,
                "named frame residency does not match generated attributes");

        auto upload = make_triangle();
        upload.uv_tangent_layers.clear();
        upload.attributes.clear();
        std::vector<std::string> diagnostics;
        append_cycles_named_uv_layers(upload, mesh, residency, diagnostics);
        require(diagnostics.empty() && upload.uv_tangent_layers.size() == 1u &&
                    upload.attributes.size() == 2u + outputs,
                "UV-only upload did not retain exactly the requested frame");
        const auto &layer = upload.uv_tangent_layers.front();
        require(upload.attributes.at(layer.uv_attribute_index).id == uv_attribute_id("normalUV") &&
                    layer.undisplaced_tangent_attribute_index.has_value() &&
                    layer.tangent_attribute_index.has_value() == current_requested,
                "tangent bindings selected a different UV or displacement basis");

        recompute_cycles_tangent_space(upload, residency.default_tangents_needed);
        require(!residency.default_tangents_needed && upload.uv_tangents.empty() &&
                    upload.uv.size() == 3u,
                "named frame unexpectedly allocated the primary frame or lost UVs");
        initialize_cycles_undisplaced_tangent_space(upload);
        const auto &original = upload.attributes.at(*layer.undisplaced_tangent_attribute_index);
        require(original.id == uv_undisplaced_tangent_attribute_id("normalUV") &&
                    original.domain == attribute_domain_corner && original.values.size() == 3u,
                "original tangent has the wrong name, domain or size");
        upload.positions[1u].z = 1.f;
        recompute_cycles_tangent_space(upload, residency.default_tangents_needed);
        for (std::size_t i = 0; i < 3u; ++i) {
            const auto before = original.values[i];
            require(near_equal(before.x, -1.f) && near_equal(before.y, 0.f) &&
                        near_equal(before.z, 0.f) && near_equal(before.w, -1.f),
                    "original tangent used default UV, lost handedness or changed after displacement");
            if (current_requested) {
                const auto &current = upload.attributes.at(*layer.tangent_attribute_index);
                require(current.id == uv_tangent_attribute_id("normalUV") &&
                            current.values.size() == 3u &&
                            current.values[i].x < -0.6f && current.values[i].z < -0.6f &&
                            near_equal(current.values[i].w, -1.f),
                        "sign-only request did not use displaced geometry and named UV");
            }
        }
    }
}

void test_original_only_named_tangent_has_no_current_dependency() {
    auto upload = make_triangle();
    upload.attributes.erase(upload.attributes.begin() + 1u);
    auto &layer = upload.uv_tangent_layers.front();
    layer.tangent_attribute_index.reset();
    layer.undisplaced_tangent_attribute_index = 1u;

    // An ORIGINAL-only material must not force a redundant current tangent
    // allocation. Its immutable frame is constructed directly from the named
    // UV layer while the mesh is still undisplaced.
    initialize_cycles_undisplaced_tangent_space(upload);
    const auto &original = upload.attributes[1u];
    require(original.values.size() == 3u,
            "ORIGINAL-only named tangent was not generated");
    for (const auto tangent : original.values) {
        require(near_equal(tangent.x, 1.0f) &&
                    near_equal(tangent.y, 0.0f) &&
                    near_equal(tangent.z, 0.0f),
                "ORIGINAL-only named tangent differs from Cycles MikkTSpace");
        require_unit_sign(tangent.w,
                          "ORIGINAL-only tangent sign is invalid");
    }
}

} // namespace

int main() {
    test_current_and_original_frames_are_distinct();
    test_uv_only_named_tangent_upload();
    test_original_only_named_tangent_has_no_current_dependency();
    return EXIT_SUCCESS;
}
