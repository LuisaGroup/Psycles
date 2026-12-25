#include "../src/render/schedule/memory/attribute_residency.h"

#include <cstdlib>
#include <iostream>
#include <stdexcept>

namespace {
using namespace psycles::scene;
using namespace psycles::render::detail;
namespace svm_abi = psycles::compiler::svm;

void require(bool condition, const char *message) {
  if (!condition) { throw std::runtime_error{message}; }
}
void check_primary_frames() {
  constexpr MaterialId surface{91u}, tangent{14u}, override_mat{71u};
  constexpr GeometryId id{5u};
  SceneSnapshot snapshot;
  auto &mesh = snapshot.geometries[id];
  mesh.positions.resize(3u);
  mesh.uv.values.resize(3u);
  mesh.triangles = {{0u, 1u, 2u}};
  mesh.triangle_material_slots = {0u};
  mesh.material_slots = {surface};
  mesh.float3_attributes["surface_dpdu"].values.resize(3u);
  auto &instance = snapshot.instances[InstanceId{1u}];
  instance.geometry = id;
  svm_abi::CompiledShaderTable table;
  table.named_attributes = {{"st.tangent", 100u}, {"st0.undisplaced_tangent_sign", 101u},
                            {"surface_dpdu", 102u}};
  // Imported material IDs deliberately differ from the compiler's order.
  std::map<MaterialId, std::uint32_t> shaders{
      {surface, 2u}, {tangent, 0u}, {override_mat, 1u}};
  table.shader_node_types_used.resize(3u);
  table.shader_attribute_ids_used = {
      {svm_abi::ATTR_STD_UV_TANGENT_SIGN}, {svm_abi::ATTR_STD_RANDOM_PER_ISLAND}, {102u}};
  auto evaluate = [&] {
    table.shader_attribute_ids_in_request_order = table.shader_attribute_ids_used;
    return build_scene_attribute_residency_plan(snapshot, table, shaders).geometry(id);
  };
  auto frame = evaluate();
  require(!frame.default_tangents_needed && !frame.random_per_island_needed &&
              frame.contains(attribute_id("surface_dpdu")),
          "explicit anisotropy attribute lost or incorrectly coupled to Mikk");
  mesh.material_slots.push_back(tangent);
  instance.material_overrides = {override_mat};
  frame = evaluate();
  require(frame.default_tangents_needed && frame.random_per_island_needed,
          "unused slot or instance override was ignored");
  mesh.material_slots.resize(1u);
  instance.material_overrides.clear();
  std::swap(shaders.at(surface), shaders.at(tangent));
  for (const auto attr : {svm_abi::ATTR_STD_UV_TANGENT, svm_abi::ATTR_STD_UV_TANGENT_SIGN,
                          svm_abi::ATTR_STD_UV_TANGENT_UNDISPLACED,
                          svm_abi::ATTR_STD_UV_TANGENT_SIGN_UNDISPLACED}) {
    table.shader_attribute_ids_used[0] = {static_cast<std::uint64_t>(attr)};
    require(evaluate().default_tangents_needed, "standard tangent request was lost");
  }
  for (const auto attr : {100u, 101u}) {
    table.shader_attribute_ids_used[0] = {attr};
    require(evaluate().default_tangents_needed, "st/st0 primary frame alias was lost");
  }
  mesh.uv_layers["st0"].values.resize(3u);
  frame = evaluate();
  require(!frame.default_tangents_needed &&
              frame.contains(uv_undisplaced_tangent_attribute_id("st0")),
          "named UV took the wrong frame");
  table.shader_attribute_ids_used[0].clear();
  frame = evaluate();
  require(!frame.default_tangents_needed && !frame.random_per_island_needed,
          "replaced shader kept dead streams");
  for (const auto node : {svm_abi::NODE_OSL_SCRIPT, svm_abi::NODE_ATTR, svm_abi::NODE_NORMAL_MAP}) {
    table.shader_node_types_used[0][node] = true;
    frame = evaluate();
    require(frame.default_tangents_needed && frame.random_per_island_needed,
            "unresolved shader reads must retain both streams");
    table.shader_node_types_used[0][node] = false;
  }
  table.shader_attribute_ids_used[0] = {4096u};
  require(evaluate().default_tangents_needed, "unbound named ID must be conservative");
  table.shader_attribute_ids_used[0].clear();
  table.shader_node_types_used.clear();
  require(evaluate().default_tangents_needed, "missing shader metadata must be conservative");
}
} // namespace

int main() {
  try {
    check_primary_frames();
    // Inputs at the native compiler/geometry boundary, not an expected SVM
    // stream or a material evaluator. Native compiler request collection and
    // map packing have their separate original-Cycles oracle regressions.
    svm_abi::CompiledShaderTable table;
    table.named_attributes = {{"map.tangent_sign", 100u},
                              {"map.undisplaced_tangent", 101u},
                              {"paint", 102u}, {"unused", 103u},
                              {"map.tangent", 104u}, {"map", 105u}};
    table.shader_attribute_ids_used = {
        {}, {svm_abi::ATTR_STD_POINTINESS, 100u, 101u}, {102u}, {104u}, {105u}};
    const std::map<MaterialId, std::uint32_t> shaders{
        {MaterialId{1u}, 0u}, {MaterialId{2u}, 1u}, {MaterialId{3u}, 2u},
        {MaterialId{4u}, 3u}, {MaterialId{5u}, 4u}};
    constexpr GeometryId mesh_id{1u};
    SceneSnapshot snapshot;
    auto &mesh = snapshot.geometries[mesh_id];
    mesh.positions.resize(3u);
    mesh.triangles = {{0u, 1u, 2u}};
    mesh.triangle_material_slots = {0u};
    // Slot 1 is never selected by a primitive, but Cycles used_shaders still
    // requires its attributes. Primitive reachability would prune it wrongly.
    mesh.material_slots = {MaterialId{1u}, MaterialId{2u}};
    mesh.uv_layers["map"].values.resize(3u);
    mesh.uv_tangent_layers["map"].values.resize(3u);
    mesh.color_attributes["paint"].values.resize(3u);
    mesh.color_attributes["unused"].values.resize(3u);
    mesh.pointiness_source.emplace();
    snapshot.instances.emplace(InstanceId{1u}, InstanceDesc{
        .geometry = mesh_id, .material_overrides = {MaterialId{3u}}});
    auto plan = build_scene_attribute_residency_plan(snapshot, table, shaders);
    const auto &demand = plan.geometry(mesh_id).demand;
    require(!demand.all, "native finite attribute requests became conservative-all");
    require(demand.contains(cycles_pointiness_attribute_id),
            "unused shader slot lost its native Pointiness request");
    require(demand.contains(attribute_id("paint")), "override lost its color request");
    require(demand.contains(uv_attribute_id("map")) &&
                demand.contains(uv_tangent_attribute_id("map")) &&
                demand.contains(uv_undisplaced_tangent_attribute_id("map")),
            "native named tangent/sign request lost its MikkTSpace source");
    require(!demand.contains(attribute_id("unused")), "dead attribute was retained");
    require(plan.resident_binding_count == 5u && plan.source_binding_count == 6u,
            "native resident/source accounting is wrong");

    // Actual named color takes precedence over a tangent-looking suffix,
    // just as in the native geometry source packer.
    snapshot.instances.clear();
    mesh.material_slots = {MaterialId{4u}};
    mesh.color_attributes["map.tangent"].values.resize(3u);
    plan = build_scene_attribute_residency_plan(snapshot, table, shaders);
    require(plan.geometry(mesh_id).contains(attribute_id("map.tangent")) &&
                !plan.geometry(mesh_id).contains(uv_tangent_attribute_id("map")),
            "real color name was reinterpreted as a generated tangent");

    mesh.color_attributes.erase("map.tangent");
    ::psycles::scene::ensure_cycles_compat(mesh).byte_color_attributes["map.tangent"].values.resize(3u);
    plan = build_scene_attribute_residency_plan(snapshot, table, shaders);
    require(!plan.geometry(mesh_id).contains(uv_tangent_attribute_id("map")),
            "native byte-color name was reinterpreted as a generated tangent");

    constexpr GeometryId curve_id{2u};
    auto &curve = snapshot.curve_geometries[curve_id];
    curve.material_slots = {MaterialId{3u}, MaterialId{5u}};
    curve.uv_layers["map"].resize(2u);
    curve.color_attributes["paint"].resize(2u);
    curve.color_attributes["unused"].resize(2u);
    plan = build_scene_attribute_residency_plan(snapshot, table, shaders);
    require(plan.geometry(curve_id).contains(uv_attribute_id("map")) &&
                plan.geometry(curve_id).contains(attribute_id("paint")) &&
                !plan.geometry(curve_id).contains(attribute_id("unused")),
            "native curve attribute projection is wrong");
    const auto resident_before = plan.resident_device_bytes;
    const auto source_before = plan.source_device_bytes;
    table.named_attributes.emplace_back("strand", 106u);
    table.named_attributes.emplace_back("key", 107u);
    table.shader_attribute_ids_used[2].push_back(106u);
    table.shader_attribute_ids_used[4].push_back(107u);
    curve.float_attributes["strand"].values.resize(2u);
    curve.float_attributes["key"] = {CurveFloatAttribute::Domain::key, {1, 2, 3, 4, 5}};
    curve.float_attributes["unreferenced"].values.resize(2u);
    plan = build_scene_attribute_residency_plan(snapshot, table, shaders);
    require(plan.geometry(curve_id).contains(attribute_id("strand")) &&
                plan.geometry(curve_id).contains(attribute_id("key")) &&
                !plan.geometry(curve_id).contains(attribute_id("unreferenced")),
            "curve scalars must follow material demand");
    require(plan.resident_device_bytes == resident_before + 7u * sizeof(float) &&
                plan.source_device_bytes == source_before + 9u * sizeof(float),
            "curve scalar storage accounting is wrong");
    std::cout << "Native Cycles attribute residency passed\n";
    return EXIT_SUCCESS;
  } catch (const std::exception &error) {
    std::cerr << error.what() << '\n';
    return EXIT_FAILURE;
  }
}
