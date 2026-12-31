#include "../src/render/shaders/context/shader_identity.h"
#include <psycles/core/transform.h>
#include "../src/render/world/curve.h"
#include "../src/render/world/shaders/geometry.h"
#include "../src/render/world/shaders/objects.h"
#include "../src/render/world/scene_data.h"
#include "../src/render/world/geometry.h"

#include <psycles/compiler/graph/core_nodes.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <map>
#include <string_view>
#include <vector>

namespace {

using namespace psycles;
using namespace psycles::scene;
using namespace psycles::compiler::svm;
using namespace psycles::render::detail;

constexpr auto first_named_id = static_cast<std::uint64_t>(ATTR_STD_NUM);
constexpr auto mesh_uv_id = first_named_id;
constexpr auto mesh_color_id = first_named_id + 1u;
constexpr auto mesh_tangent_id = first_named_id + 2u;
constexpr auto mesh_tangent_sign_id = first_named_id + 3u;
constexpr auto curve_uv_id = first_named_id + 4u;
constexpr auto missing_light_attribute_id = first_named_id + 5u;

constexpr MaterialId mesh_material{10u};
constexpr MaterialId curve_material{11u};
constexpr MaterialId light_material{12u};
constexpr MaterialId world_material{13u};
constexpr GeometryId mesh_id{20u};
constexpr GeometryId curve_id{30u};
constexpr InstanceId mesh_instance_id{40u};
constexpr InstanceId curve_instance_id{41u};
constexpr LightId light_id{50u};

void require(bool condition, std::string_view message) {
  if (!condition) {
    std::cerr << message << '\n';
    std::exit(1);
  }
}

[[nodiscard]] const AttributeMap &
entry(const GeometrySceneImage &image, std::uint32_t geometry_index,
      std::uint64_t id) {
  auto offset = static_cast<std::size_t>(
      image.attributes.geometries.at(geometry_index).attribute_map_offset);
  while (offset < image.attributes.attribute_map.size()) {
    const auto &candidate = image.attributes.attribute_map[offset];
    if (candidate.id == id) {
      return candidate;
    }
    require(candidate.id != static_cast<std::uint64_t>(ATTR_STD_NONE),
            "requested attribute is absent from the map");
    offset += static_cast<std::size_t>(ATTR_PRIM_TYPES);
  }
  require(false, "attribute map walk escaped the host image");
  return image.attributes.attribute_map.front();
}

struct Fixture {
  SceneSnapshot snapshot;
  CompiledShaderTable compilation;
  std::map<MaterialId, std::uint32_t> material_shader_indices;
  std::vector<GeometryUpload> uploads;
  std::map<GeometryId, std::uint32_t> resource_geometry_indices;
  std::map<GeometryId, std::uint32_t> triangle_primitive_offsets;
  std::map<GeometryId, std::uint32_t> curve_primitive_offsets;

  [[nodiscard]] std::vector<InstanceIntersectionPlan>
  intersection_plans() const {
    return build_instance_intersection_plan(snapshot, {});
  }

  [[nodiscard]] GeometrySceneImage build(
      std::span<const InstanceIntersectionPlan> plans) const {
    const auto identities = plan_object_identities(snapshot);
    require(identities.valid, identities.diagnostic);
    return build_geometry_scene_image(
        snapshot, compilation, material_shader_indices, identities,
        plans, uploads, resource_geometry_indices,
        triangle_primitive_offsets, curve_primitive_offsets);
  }

  [[nodiscard]] GeometrySceneImage build() const {
    const auto plans = intersection_plans();
    return build(plans);
  }
};

[[nodiscard]] Fixture make_fixture() {
  Fixture fixture;
  fixture.compilation.table.valid = true;
  fixture.compilation.table.shader_count = 4u;
  fixture.compilation.shader_attribute_ids_in_request_order = {
      {mesh_color_id, static_cast<std::uint64_t>(ATTR_STD_VERTEX_COLOR),
       mesh_uv_id, mesh_tangent_id, mesh_tangent_sign_id,
       static_cast<std::uint64_t>(ATTR_STD_UV),
       static_cast<std::uint64_t>(ATTR_STD_UV_TANGENT),
       static_cast<std::uint64_t>(ATTR_STD_UV_TANGENT_SIGN),
       static_cast<std::uint64_t>(ATTR_STD_UV_TANGENT_UNDISPLACED),
       static_cast<std::uint64_t>(ATTR_STD_UV_TANGENT_SIGN_UNDISPLACED),
       static_cast<std::uint64_t>(ATTR_STD_GENERATED),
       static_cast<std::uint64_t>(ATTR_STD_GENERATED_TRANSFORM),
       static_cast<std::uint64_t>(ATTR_STD_RANDOM_PER_ISLAND)},
      {curve_uv_id, static_cast<std::uint64_t>(ATTR_STD_CURVE_INTERCEPT),
       static_cast<std::uint64_t>(ATTR_STD_CURVE_LENGTH),
       static_cast<std::uint64_t>(ATTR_STD_CURVE_RANDOM)},
      {missing_light_attribute_id},
      {}};
  fixture.compilation.named_attributes = {
      {"UVMap", mesh_uv_id},
      {"Color", mesh_color_id},
      {"UVMap.tangent", mesh_tangent_id},
      {"UVMap.tangent_sign", mesh_tangent_sign_id},
      {"StrandUV", curve_uv_id},
      {"light-only-missing", missing_light_attribute_id}};
  fixture.material_shader_indices = {{mesh_material, 0u},
                                     {curve_material, 1u},
                                     {light_material, 2u},
                                     {world_material, 3u}};

  fixture.snapshot.materials.emplace(
      mesh_material, MaterialDesc{.name = "mesh", .source_metadata = ::psycles::scene::MaterialSourceMetadata{.shader_index = 0u}});
  ShaderGraph curve_shader;
  const auto volume =
      curve_shader.add_node(compiler::node_type::volume_absorption,
                            "Volume Absorption");
  curve_shader.set_root(ShaderDomain::volume,
                        OutputRef{.node = volume, .socket = "Volume"});
  fixture.snapshot.materials.emplace(
      curve_material,
      MaterialDesc{.name = "curve volume",
                   .shader = std::move(curve_shader),
                   .source_metadata = ::psycles::scene::MaterialSourceMetadata{.shader_index = 1u}});
  fixture.snapshot.materials.emplace(
      light_material,
      MaterialDesc{.name = "light", .source_metadata = ::psycles::scene::MaterialSourceMetadata{.shader_index = 2u}});
  fixture.snapshot.materials.emplace(
      world_material,
      MaterialDesc{.name = "world", .source_metadata = ::psycles::scene::MaterialSourceMetadata{.shader_index = 3u}});

  TriangleMeshDesc mesh;
  mesh.name = "post-displacement mesh";
  mesh.positions = {{-100.0f, -100.0f, -100.0f},
                    {-101.0f, -100.0f, -100.0f},
                    {-100.0f, -101.0f, -100.0f}};
  mesh.triangles = {{0u, 1u, 2u}};
  mesh.material_slots = {mesh_material};
  mesh.default_color_attribute = "Color";
  mesh.uv_layers.emplace(
      "UVMap", MeshAttribute<Vec2f>{
                   .domain = MeshAttributeDomain::corner,
                   .values = {{0.0f, 0.0f}, {1.0f, 0.0f}, {0.0f, 1.0f}}});
  ::psycles::scene::ensure_source_metadata(mesh).byte_color_attributes.emplace(
      "Color",
      MeshAttribute<std::array<std::uint8_t, 4u>>{
          .domain = MeshAttributeDomain::corner,
          .values = {
              {{1u, 2u, 3u, 4u}}, {{5u, 6u, 7u, 8u}}, {{9u, 10u, 11u, 12u}}}});
  fixture.snapshot.geometries.emplace(mesh_id, mesh);

  CurveGeometryDesc curve;
  curve.name = "hair";
  curve.shape = CurveShape::thick;
  curve.keys = {{2.0f, 3.0f, 4.0f, 0.1f}, {5.0f, 6.0f, 7.0f, 0.2f}};
  curve.curve_first_key = {0u};
  curve.material_slots = {curve_material};
  curve.curve_material_slots = {0u};
  curve.default_uv_layer = "StrandUV";
  curve.uv_layers.emplace("StrandUV", std::vector<Vec2f>{{0.25f, 0.75f}});
  curve.intercept = {0.0f, 1.0f};
  curve.length = {3.5f};
  curve.random = {0.625f};
  fixture.snapshot.curve_geometries.emplace(curve_id, curve);

  fixture.snapshot.instances.emplace(curve_instance_id,
                                     InstanceDesc{.name = "hair object",
                                                  .geometry = curve_id,
                                                  .source_metadata = ::psycles::scene::InstanceSourceMetadata{.object_index = 1u}});
  fixture.snapshot.instances.emplace(mesh_instance_id,
                                     InstanceDesc{.name = "mesh object",
                                                  .geometry = mesh_id,
                                                  .source_metadata = ::psycles::scene::InstanceSourceMetadata{.object_index = 4u}});
  fixture.snapshot.lights.emplace(light_id,
                                  LightDesc{.name = "analytic light",
                                            .shader = light_material,
                                            .source_metadata = ::psycles::scene::LightSourceMetadata{.object_index = 2u}});
  fixture.snapshot.world_shader = world_material;
  ::psycles::scene::ensure_source_metadata(fixture.snapshot).object_count = 8u;
  ::psycles::scene::ensure_source_metadata(fixture.snapshot).background_object_index = 7u;

  GeometryUpload upload;
  upload.attribute_domains = geometry_uv_corner | geometry_uv_tangent_corner;
  upload.default_uv_available = true;
  upload.positions = {
      {10.0f, 11.0f, 12.0f}, {13.0f, 14.0f, 15.0f}, {16.0f, 17.0f, 18.0f}};
  upload.intersection_positions = upload.positions;
  upload.normals = {{0.0f, 0.0f, 1.0f}, {0.0f, 1.0f, 0.0f}, {1.0f, 0.0f, 0.0f}};
  upload.uv = {{0.0f, 0.0f}, {1.0f, 0.0f}, {0.0f, 1.0f}};
  upload.uv_tangents = {{1.0f, 0.0f, 0.0f, -1.0f},
                        {1.0f, 0.0f, 0.0f, 1.0f},
                        {1.0f, 0.0f, 0.0f, -1.0f}};
  upload.generated = {
      {0.1f, 0.2f, 0.3f}, {0.4f, 0.5f, 0.6f}, {0.7f, 0.8f, 0.9f}};
  upload.triangles = {{0u, 2u, 1u}};
  upload.triangle_random_per_island = {0.375f};
  upload.attributes.emplace_back(
      AttributeUpload{.id = uv_tangent_attribute_id("UVMap"),
                      .domain = pack_attribute_layout(attribute_domain_corner),
                      .values = {{0.0f, 1.0f, 0.0f, -1.0f},
                                 {0.0f, 1.0f, 0.0f, 1.0f},
                                 {0.0f, 1.0f, 0.0f, -1.0f}}});
  fixture.uploads.emplace_back(std::move(upload));
  fixture.resource_geometry_indices.emplace(mesh_id, 0u);
  fixture.triangle_primitive_offsets.emplace(mesh_id, 5u);
  fixture.curve_primitive_offsets.emplace(curve_id, 9u);
  return fixture;
}

void test_exact_post_displacement_scene_image() {
  const auto fixture = make_fixture();
  const auto image = fixture.build();
  require(image.valid, image.diagnostic);

  const auto curve_geometry = image.attribute_geometry_indices.at(curve_id);
  const auto mesh_geometry = image.attribute_geometry_indices.at(mesh_id);
  require(curve_geometry == 0u &&
              image.light_attribute_geometry_indices.at(light_id) == 1u &&
              mesh_geometry == 2u &&
              image.background_attribute_geometry_index == 3u,
          "Cycles object-derived geometry order changed");

  const auto mesh_map =
      image.attributes.geometries[mesh_geometry].attribute_map_offset;
  const std::array expected_mesh_request_order{
      mesh_color_id,
      static_cast<std::uint64_t>(ATTR_STD_VERTEX_COLOR),
      mesh_uv_id,
      mesh_tangent_id,
      mesh_tangent_sign_id,
      static_cast<std::uint64_t>(ATTR_STD_UV),
      static_cast<std::uint64_t>(ATTR_STD_UV_TANGENT),
      static_cast<std::uint64_t>(ATTR_STD_UV_TANGENT_SIGN),
      static_cast<std::uint64_t>(ATTR_STD_UV_TANGENT_UNDISPLACED),
      static_cast<std::uint64_t>(ATTR_STD_UV_TANGENT_SIGN_UNDISPLACED),
      static_cast<std::uint64_t>(ATTR_STD_GENERATED),
      static_cast<std::uint64_t>(ATTR_STD_GENERATED_TRANSFORM),
      static_cast<std::uint64_t>(ATTR_STD_RANDOM_PER_ISLAND)};
  for (auto i = std::size_t{}; i < expected_mesh_request_order.size(); ++i) {
    require(image.attributes
                    .attribute_map[mesh_map + i * static_cast<std::size_t>(
                                                      ATTR_PRIM_TYPES)]
                    .id == expected_mesh_request_order[i],
            "shader request order changed while packing geometry");
  }

  require(
      image.attributes.tri_verts.size() == 3u &&
          image.attributes.tri_verts[0u].x == 10.0f &&
          image.attributes.tri_verts[2u].z == 18.0f,
      "geometry image used source positions instead of finalized positions");
  require(image.attributes.geometries[mesh_geometry].normal_offset == 0 &&
              image.attributes.attributes_normal[0u].value ==
                  pack_geometry_normal({0.0f, 0.0f, 1.0f}).value,
          "finalized normal storage changed");
  require(entry(image, mesh_geometry, mesh_color_id).element ==
                  ATTR_ELEMENT_CORNER_BYTE &&
              image.attributes.attributes_uchar4.size() == 6u &&
              image.attributes.attributes_uchar4[0u].x == 1u,
          "named/default byte color did not retain Cycles storage");
  require(entry(image, mesh_geometry, mesh_tangent_id).type ==
                  NODE_ATTR_FLOAT3 &&
              entry(image, mesh_geometry, mesh_tangent_sign_id).type ==
                  NODE_ATTR_FLOAT &&
              image.attributes.attributes_float3.front().y == 1.0f,
          "named tangent vector/sign storage changed");
  require(
      entry(image, mesh_geometry, ATTR_STD_UV_TANGENT_UNDISPLACED).element ==
              ATTR_ELEMENT_CORNER &&
          entry(image, mesh_geometry,
                ATTR_STD_UV_TANGENT_SIGN_UNDISPLACED).element ==
              ATTR_ELEMENT_CORNER,
      "bump-only undisplaced tangent did not reuse the current Mikk frame");
  require(image.triangle_vertex_indices.size() == 6u &&
              image.triangle_vertex_indices[5u].x == 0u &&
              image.triangle_vertex_indices[5u].y == 2u &&
              image.triangle_vertex_indices[5u].z == 1u,
          "global triangle table did not use finalized local indices");
  require(image.triangle_shaders.size() == 6u &&
              image.triangle_shaders[5u] ==
                  psycles::render::shaders::identity::surface(0u, false),
          "global tri_shader image changed");

  require(image.attributes.curve_keys.size() == 2u &&
              image.attributes.curve_keys[0u].x == 2.0f &&
              image.attributes.curve_keys[1u].w == 0.2f,
          "curve position/radius storage changed");
  require(image.curves.size() == 10u && image.curves[9u].first_key == 0 &&
              image.curves[9u].num_keys == 2 &&
              image.curves[9u].type == PRIMITIVE_CURVE_THICK &&
              std::bit_cast<std::uint32_t>(image.curves[9u].shader_id) ==
                  psycles::render::shaders::identity::surface(1u, false),
          "global KernelCurve image changed");
  require(entry(image, curve_geometry, ATTR_STD_CURVE_INTERCEPT).offset == 0 &&
              entry(image, curve_geometry, ATTR_STD_CURVE_LENGTH).offset ==
                  -7 &&
              entry(image, curve_geometry, ATTR_STD_CURVE_RANDOM).offset == -6,
          "curve-domain offset correction changed");
  require(entry(image, 1u, missing_light_attribute_id).element ==
              ATTR_ELEMENT_NONE,
          "missing analytic-light attribute was fabricated");
}

void test_triangle_shader_image_matches_cycles_pack_shaders() {
  {
    auto fixture = make_fixture();
    fixture.snapshot.geometries.at(mesh_id).triangle_smooth = {1u};
    const auto image = fixture.build();
    require(image.valid, image.diagnostic);
    require(image.triangle_shaders[5u] ==
                psycles::render::shaders::identity::surface(0u, true),
            "authored smooth triangle lost SHADER_SMOOTH_NORMAL");
  }
  {
    auto fixture = make_fixture();
    fixture.snapshot.geometries.at(mesh_id).triangle_smooth = {0u};
    fixture.uploads.front().attribute_domains |= geometry_normal_corner;
    const auto image = fixture.build();
    require(image.valid, image.diagnostic);
    require(image.triangle_shaders[5u] ==
                psycles::render::shaders::identity::surface(0u, true),
            "corner normals did not override authored triangle flatness");
  }
  {
    auto fixture = make_fixture();
    auto &mesh = fixture.snapshot.geometries.at(mesh_id);
    mesh.material_slots.emplace_back(light_material);
    mesh.triangle_material_slots = {99u};
    const auto image = fixture.build();
    require(image.valid, image.diagnostic);
    require(image.triangle_shaders[5u] ==
                psycles::render::shaders::identity::surface(2u, false),
            "Cycles last-slot material clamp changed");
  }
  {
    auto fixture = make_fixture();
    fixture.snapshot.instances.at(mesh_instance_id).material_overrides = {
        light_material};
    const auto image = fixture.build();
    require(image.valid, image.diagnostic);
    require(image.triangle_shaders[5u] ==
                psycles::render::shaders::identity::surface(2u, false),
            "object-resolved used-shader array was ignored");
  }
  {
    auto fixture = make_fixture();
    fixture.snapshot.instances.at(mesh_instance_id).material_overrides = {
        light_material};
    fixture.snapshot.instances.emplace(
        InstanceId{42u}, InstanceDesc{.name = "incompatible mesh user",
                                      .geometry = mesh_id,
                                      .source_metadata = ::psycles::scene::InstanceSourceMetadata{.object_index = 3u}});
    // A shared mesh is object-space in Cycles; remove the single-user static
    // transform image so this case reaches the independent shader-array
    // consistency proof.
    fixture.uploads.front().intersection_positions.clear();
    const auto image = fixture.build();
    require(!image.valid &&
                image.diagnostic.find("distinct used-shader arrays") !=
                    std::string::npos,
            "one native tri_shader image represented incompatible users: " +
                image.diagnostic);
  }
}

void test_static_transform_applies_to_cycles_typed_geometry() {
  auto fixture = make_fixture();
  Mat4f transform;
  // (x, y, z) -> (y + 4, 2x - 5, 3z + 6). The non-uniform reflected
  // transform distinguishes the inverse-transpose normal rule from both a
  // point transform and a row/column-major mix-up.
  transform.elements = {
      0.0f, 2.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f, 0.0f,
      0.0f, 0.0f, 3.0f, 0.0f, 4.0f, -5.0f, 6.0f, 1.0f};
  fixture.snapshot.instances.at(mesh_instance_id).transform = transform;
  auto &upload = fixture.uploads.front();
  upload.normals.front() = {0.6f, 0.8f, 0.0f};
  upload.intersection_positions.clear();
  for (const auto position : upload.positions) {
    const auto transformed = psycles::core::transform::point(
        transform, Vec3f{position.x, position.y, position.z});
    upload.intersection_positions.emplace_back(
        luisa::make_float3(transformed.x, transformed.y, transformed.z));
  }

  const auto image = fixture.build();
  require(image.valid, image.diagnostic);
  const auto geometry = image.attribute_geometry_indices.at(mesh_id);
  require(image.attributes.tri_verts[0u].x == 15.0f &&
              image.attributes.tri_verts[0u].y == 15.0f &&
              image.attributes.tri_verts[0u].z == 42.0f,
          "static Cycles mesh position was not packed in world space");
  require(image.attributes.attributes_normal[0u].value ==
              pack_geometry_normal({0.9363292f, 0.35112345f, 0.0f}).value,
          "static Cycles mesh normal did not use inverse transpose");
  const auto tangent_offset = static_cast<std::size_t>(
      entry(image, geometry, ATTR_STD_UV_TANGENT).offset +
      static_cast<std::int32_t>(
          3u * fixture.triangle_primitive_offsets.at(mesh_id)));
  require(image.attributes.attributes_float3[tangent_offset].x == 1.0f &&
              image.attributes.attributes_float3[tangent_offset].y == 0.0f &&
              image.attributes.attributes_float3[tangent_offset].z == 0.0f,
          "object-space Cycles tangent was transformed with mesh geometry");
}

void test_dense_object_image_uses_exact_post_geometry_state() {
  auto fixture = make_fixture();
  auto &mesh_instance =
      fixture.snapshot.instances.at(mesh_instance_id);
  ::psycles::scene::ensure_source_metadata(mesh_instance).asset_name = "Geometry collection";
  ::psycles::scene::ensure_source_metadata(mesh_instance).random_id = 0x12345678u;
  mesh_instance.object_color = {0.125f, 0.25f, 0.5f};
  mesh_instance.object_alpha = 0.75f;
  mesh_instance.object_pass_id = 19;
  mesh_instance.visibility_mask =
      visibility_bit(RayVisibility::camera) |
      visibility_bit(RayVisibility::transmission) |
      visibility_bit(RayVisibility::shadow);
  mesh_instance.is_shadow_catcher = true;
  ::psycles::scene::ensure_source_metadata(mesh_instance).particle_source =
      ParticleSource{.system = 11u, .source_index = 37u};
  ::psycles::scene::ensure_source_metadata(fixture.snapshot).background_asset_name = "World asset";
  ::psycles::scene::ensure_source_metadata(fixture.snapshot).background_light_group = 6;

  // Catmull--Rom's first two segments overshoot below the minimum authored
  // key x=0. The post-displacement mesh occupies only that overshoot region,
  // so SD_OBJECT_INTERSECTS_VOLUME proves that object classification used the
  // exact procedural AABBs rather than a key-center approximation.
  auto &curve = fixture.snapshot.curve_geometries.at(curve_id);
  curve.keys = {{0.0f, 0.0f, 0.0f, 0.001f},
                {0.0f, 0.0f, 0.0f, 0.001f},
                {1.0f, 0.0f, 0.0f, 0.001f},
                {10.0f, 0.0f, 0.0f, 0.001f}};
  curve.intercept = {0.0f, 0.25f, 0.5f, 1.0f};
  auto &upload = fixture.uploads.front();
  upload.positions = {{-0.060f, -0.0005f, 0.0f},
                      {-0.040f, -0.0005f, 0.0f},
                      {-0.050f, 0.0005f, 0.0f}};
  upload.intersection_positions = upload.positions;

  const auto curve_interval = build_curve_geometry_bounds(curve);
  require(curve_interval.valid && curve_interval.minimum.x < -0.060f,
          "Catmull--Rom overshoot disappeared from production curve bounds");

  const auto geometry_image = fixture.build();
  require(geometry_image.valid, geometry_image.diagnostic);
  const auto identities = plan_object_identities(fixture.snapshot);
  require(identities.valid, identities.diagnostic);
  const std::array particle_inputs{
      ParticleTableObject{.object_index = 1u},
      ParticleTableObject{.object_index = 2u},
      ParticleTableObject{
          .object_index = 4u,
          .needs_particle = true,
          .source = ::psycles::scene::particle_source_of(mesh_instance)},
      ParticleTableObject{.object_index = 7u}};
  const auto particles = pack_particle_table(particle_inputs);
  require(particles.valid, particles.diagnostic);
  const auto plans = fixture.intersection_plans();
  const auto image = build_object_scene_image(
      fixture.snapshot, identities, particles, geometry_image, plans,
      fixture.uploads, fixture.resource_geometry_indices);
  require(image.valid, image.diagnostic);
  require(image.objects.size() == 8u && image.object_flags.size() == 8u,
          "declared Cycles object extent was compacted");
  for (const auto hole : {0u, 3u, 5u, 6u}) {
    require(image.object_flags[hole] == 0u &&
                image.objects[hole].tfm.x.x == 0.0f &&
                image.objects[hole].primitive_type == 0,
            "unsupported source object did not remain a zero hole");
  }

  const auto &curve_object = image.objects[1u];
  const auto curve_geometry =
      geometry_image.attribute_geometry_indices.at(curve_id);
  require(curve_object.numverts == 4 && curve_object.numprims == 0 &&
              curve_object.primitive_type == PRIMITIVE_CURVE_THICK &&
              curve_object.attribute_map_offset ==
                  geometry_image.attributes.geometries[curve_geometry]
                      .attribute_map_offset &&
              (image.object_flags[1u] & SD_OBJECT_HAS_VOLUME) != 0u,
          "curve KernelObject did not use finalized geometry/volume state");

  const auto &mesh_object = image.objects[4u];
  const auto mesh_geometry =
      geometry_image.attribute_geometry_indices.at(mesh_id);
  const auto expected_visibility =
      PATH_RAY_VISIBILITY_CAMERA | PATH_RAY_VISIBILITY_TRANSMIT |
      PATH_RAY_VISIBILITY_SHADOW;
  require(mesh_object.numverts == 3 && mesh_object.numprims == 1 &&
              mesh_object.primitive_type == PRIMITIVE_TRIANGLE &&
              mesh_object.attribute_map_offset ==
                  geometry_image.attributes.geometries[mesh_geometry]
                      .attribute_map_offset &&
              mesh_object.particle_index == 1 &&
              mesh_object.visibility ==
                  (expected_visibility | (expected_visibility << 16u)) &&
              mesh_object.color.x == 0.125f &&
              mesh_object.alpha == 0.75f && mesh_object.pass_id == 19.0f,
          "mesh KernelObject lost exact source or finalized geometry state");
  require((image.object_flags[4u] & SD_OBJECT_TRANSFORM_APPLIED) != 0u &&
              (image.object_flags[4u] & SD_OBJECT_SHADOW_CATCHER) != 0u &&
              (image.object_flags[4u] & SD_OBJECT_INTERSECTS_VOLUME) != 0u,
          "post-geometry object flags changed");

  require(image.objects[2u].primitive_type == PRIMITIVE_LAMP &&
              image.objects[7u].primitive_type == PRIMITIVE_LAMP &&
              image.objects[7u].lightgroup == 6 &&
              (image.object_flags[7u] & SD_OBJECT_SHADOW_CATCHER) != 0u,
          "analytic/background object projection changed");
}

void test_object_image_rejects_unpreserved_relations() {
  auto fixture = make_fixture();
  const auto geometry_image = fixture.build();
  require(geometry_image.valid, geometry_image.diagnostic);
  const auto identities = plan_object_identities(fixture.snapshot);
  require(identities.valid, identities.diagnostic);
  const std::array particle_inputs{
      ParticleTableObject{.object_index = 1u},
      ParticleTableObject{.object_index = 2u},
      ParticleTableObject{.object_index = 4u},
      ParticleTableObject{.object_index = 7u}};
  const auto particles = pack_particle_table(particle_inputs);
  require(particles.valid, particles.diagnostic);

  ::psycles::scene::ensure_source_metadata(fixture.snapshot).uses_light_linking = true;
  auto plans = fixture.intersection_plans();
  require(!build_object_scene_image(
               fixture.snapshot, identities, particles, geometry_image, plans,
               fixture.uploads, fixture.resource_geometry_indices)
               .valid,
          "unpreserved Cycles light-link sets were silently defaulted");

  ::psycles::scene::ensure_source_metadata(fixture.snapshot).uses_light_linking = false;
  fixture.snapshot.instances.at(mesh_instance_id).motion.emplace_back(
      MotionTransform{});
  plans = fixture.intersection_plans();
  require(!build_object_scene_image(
               fixture.snapshot, identities, particles, geometry_image, plans,
               fixture.uploads, fixture.resource_geometry_indices)
               .valid,
          "unfinalized Cycles object motion was silently erased");

  fixture.snapshot.instances.at(mesh_instance_id).motion.clear();
  plans = fixture.intersection_plans();
  std::swap(plans[0u], plans[1u]);
  require(!build_object_scene_image(
               fixture.snapshot, identities, particles, geometry_image, plans,
               fixture.uploads, fixture.resource_geometry_indices)
               .valid,
          "permuted object intersection plan was accepted");
}

void test_invalid_relations_reject_the_whole_transaction() {
  {
    auto fixture = make_fixture();
    fixture.uploads[0u].intersection_positions.clear();
    const auto image = fixture.build();
    require(!image.valid &&
                image.diagnostic.find("world-space intersection image") !=
                    std::string::npos,
            "static-transform plan without its position image was accepted");
  }
  {
    auto fixture = make_fixture();
    auto plans = fixture.intersection_plans();
    std::swap(plans[0u], plans[1u]);
    const auto image = fixture.build(plans);
    require(!image.valid &&
                image.diagnostic.find("wrong instance order") !=
                    std::string::npos,
            "permuted Cycles intersection plan was accepted");
  }
  {
    auto fixture = make_fixture();
    fixture.snapshot.instances.emplace(
        InstanceId{42u}, InstanceDesc{.name = "second mesh user",
                                      .geometry = mesh_id,
                                      .source_metadata = ::psycles::scene::InstanceSourceMetadata{.object_index = 3u}});
    auto plans = fixture.intersection_plans();
    const auto first_mesh = std::ranges::find_if(
        plans, [](const InstanceIntersectionPlan &plan) {
          return plan.instance == mesh_instance_id;
        });
    require(first_mesh != plans.end(), "mesh intersection plan is absent");
    first_mesh->transform_applied = true;
    const auto image = fixture.build(plans);
    require(!image.valid &&
                image.diagnostic.find("shared mesh geometry") !=
                    std::string::npos,
            "static transform of shared Cycles geometry was accepted");
  }
  {
    auto fixture = make_fixture();
    fixture.uploads[0u].attributes.clear();
    const auto image = fixture.build();
    require(!image.valid &&
                image.diagnostic.find("post-displacement source is absent") !=
                    std::string::npos,
            "requested named tangent without a finalized source was accepted");
  }
  {
    auto fixture = make_fixture();
    constexpr GeometryId second_mesh_id{21u};
    auto second_mesh = fixture.snapshot.geometries.at(mesh_id);
    second_mesh.name = "overlapping mesh";
    fixture.snapshot.geometries.emplace(second_mesh_id, std::move(second_mesh));
    fixture.snapshot.instances.emplace(
        InstanceId{42u}, InstanceDesc{.name = "overlapping object",
                                      .geometry = second_mesh_id,
                                      .source_metadata = ::psycles::scene::InstanceSourceMetadata{.object_index = 3u}});
    fixture.uploads.emplace_back(fixture.uploads.front());
    fixture.resource_geometry_indices.emplace(second_mesh_id, 1u);
    fixture.triangle_primitive_offsets.emplace(second_mesh_id, 5u);
    const auto image = fixture.build();
    require(!image.valid &&
                image.diagnostic.find("intervals overlap") != std::string::npos,
            "overlapping Cycles primitive intervals were accepted");
  }
  {
    auto fixture = make_fixture();
    fixture.snapshot.curve_geometries.at(curve_id).curve_first_key = {3u};
    const auto image = fixture.build();
    require(!image.valid &&
                image.diagnostic.find("key interval") != std::string::npos,
            "out-of-domain KernelCurve key interval was accepted");
  }
  {
    auto fixture = make_fixture();
    fixture.compilation.table.valid = false;
    require(!fixture.build().valid,
            "invalid shader-table type state entered a geometry image");
  }
}

void test_streaming_release_matches_retained_scene_image() {
  const auto baseline_fixture = make_fixture();
  const auto baseline = baseline_fixture.build();
  require(baseline.valid, baseline.diagnostic);

  auto streaming_fixture = make_fixture();
  const auto plans = streaming_fixture.intersection_plans();
  const auto identities = plan_object_identities(streaming_fixture.snapshot);
  require(identities.valid, identities.diagnostic);
  const auto streamed = build_geometry_scene_image(
      streaming_fixture.snapshot, streaming_fixture.compilation,
      streaming_fixture.material_shader_indices, identities, plans,
      streaming_fixture.uploads, streaming_fixture.resource_geometry_indices,
      streaming_fixture.triangle_primitive_offsets,
      streaming_fixture.curve_primitive_offsets,
      streaming_fixture.uploads, &streaming_fixture.snapshot);
  require(streamed.valid, streamed.diagnostic);

  const auto bytes_equal = [](const auto &a, const auto &b) {
    return a.size() == b.size() &&
           (a.empty() ||
            std::memcmp(a.data(), b.data(), a.size() * sizeof(a[0])) == 0);
  };
  require(bytes_equal(streamed.attributes.attribute_map,
                      baseline.attributes.attribute_map),
          "streamed attribute_map mismatch");
  require(bytes_equal(streamed.attributes.tri_verts,
                      baseline.attributes.tri_verts),
          "streamed tri_verts mismatch");
  require(bytes_equal(streamed.attributes.attributes_float,
                      baseline.attributes.attributes_float),
          "streamed attributes_float mismatch");
  require(bytes_equal(streamed.attributes.attributes_float2,
                      baseline.attributes.attributes_float2),
          "streamed attributes_float2 mismatch");
  require(bytes_equal(streamed.attributes.attributes_float3,
                      baseline.attributes.attributes_float3),
          "streamed attributes_float3 mismatch");
  require(bytes_equal(streamed.attributes.attributes_float4,
                      baseline.attributes.attributes_float4),
          "streamed attributes_float4 mismatch");
  require(bytes_equal(streamed.attributes.attributes_normal,
                      baseline.attributes.attributes_normal),
          "streamed attributes_normal mismatch");
  require(bytes_equal(streamed.triangle_vertex_indices,
                      baseline.triangle_vertex_indices),
          "streamed triangle_vertex_indices mismatch");
  require(bytes_equal(streamed.triangle_shaders, baseline.triangle_shaders),
          "streamed triangle_shaders mismatch");

  const auto &up = streaming_fixture.uploads.at(0u);
  require(up.normals.empty() && up.uv.empty() && up.uv_tangents.empty() &&
              up.generated.empty() && up.attributes.empty(),
          "streaming release did not free consumed upload shading arrays");
  require(!up.positions.empty() && !up.triangles.empty(),
          "streaming release unexpectedly dropped positions/triangles needed by objects/lights");
  const auto &mg = streaming_fixture.snapshot.geometries.at(mesh_id);
  require(mg.positions.empty() && mg.triangles.empty() &&
              mg.uv_layers.empty() && mg.color_attributes.empty(),
          "streaming release did not free consumed mutable snapshot arrays");
}

} // namespace

int main() {
  test_exact_post_displacement_scene_image();
  test_triangle_shader_image_matches_cycles_pack_shaders();
  test_static_transform_applies_to_cycles_typed_geometry();
  test_dense_object_image_uses_exact_post_geometry_state();
  test_object_image_rejects_unpreserved_relations();
  test_invalid_relations_reject_the_whole_transaction();
  test_streaming_release_matches_retained_scene_image();
  std::cout << "Luisa Cycles SVM geometry scene tests passed\n";
  return 0;
}
