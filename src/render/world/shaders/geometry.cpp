#include "geometry.h"
#include <psycles/core/transform.h>

#include "../scene_data.h"
#include "../geometry.h"

#include "../../shaders/context/shader_identity.h"
#include "../geometry/curve_bezier_controls.h"
#include "../generated_coordinates.h"

#include <luisa/core/logging.h>
#include <psycles/compiler/svm/attribute_request.h>
#include <psycles/core/parallel.h>
#include <psycles/render/shaders/nodes/cloud.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <set>
#include <span>
#include <string_view>
#include <thread>
#include <tuple>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace psycles::render::detail {
namespace {

using namespace compiler::svm;

enum class OrderedGeometryKind : std::uint8_t {
  mesh,
  curve,
  light,
  background,
};

struct OrderedGeometry {
  std::uint64_t order{};
  OrderedGeometryKind kind{};
  std::uint64_t id{};
};

struct StaticMeshTransform {
  const scene::InstanceDesc *instance{};
  const InstanceIntersectionPlan *plan{};
};

struct GeometryInstanceUser {
  std::uint32_t object_index{};
  const scene::InstanceDesc *instance{nullptr};
};

struct GeometryPackingStats {
  std::uint64_t compact_ptex_meshes{};
  std::uint64_t compact_ptex_tris{};
  std::uint64_t fallback_ptex_meshes{};
  std::uint64_t fallback_ptex_tris{};
  std::uint64_t vertex_normal_meshes{};
  std::uint64_t vertex_normal_verts{};
  std::uint64_t corner_normal_meshes{};
  std::uint64_t corner_normal_corners{};

  void merge(const GeometryPackingStats &other) noexcept {
    compact_ptex_meshes += other.compact_ptex_meshes;
    compact_ptex_tris += other.compact_ptex_tris;
    fallback_ptex_meshes += other.fallback_ptex_meshes;
    fallback_ptex_tris += other.fallback_ptex_tris;
    vertex_normal_meshes += other.vertex_normal_meshes;
    vertex_normal_verts += other.vertex_normal_verts;
    corner_normal_meshes += other.corner_normal_meshes;
    corner_normal_corners += other.corner_normal_corners;
  }
};

[[nodiscard]] GeometrySceneImage reject(std::string diagnostic) {
  GeometrySceneImage result;
  result.diagnostic = std::move(diagnostic);
  return result;
}

[[nodiscard]] packed_float3 pack(luisa::float3 value) noexcept {
  return {value.x, value.y, value.z};
}

[[nodiscard]] packed_float3 pack(Vec3f value) noexcept {
  return {value.x, value.y, value.z};
}

[[nodiscard]] packed_float2 pack(luisa::float2 value) noexcept {
  return {value.x, value.y};
}

[[nodiscard]] packed_float2 pack(Vec2f value) noexcept {
  return {value.x, value.y};
}

[[nodiscard]] packed_float4 pack(Vec4f value) noexcept {
  return {value.x, value.y, value.z, value.w};
}

[[nodiscard]] PackedTransform pack_transform(const Mat4f &matrix) noexcept {
  const auto &e = matrix.elements;
  return {.x = {e[0u], e[4u], e[8u], e[12u]},
          .y = {e[1u], e[5u], e[9u], e[13u]},
          .z = {e[2u], e[6u], e[10u], e[14u]}};
}

// The Cycles octahedral packer expects a direction. Its small absolute
// denominator guard would otherwise tilt short but valid authoring normals.
// Keep the length separately so normalize(sum(b_i * n_i)) is preserved.
struct NormalVector {
  packed_float3 direction;
  float length;
};

[[nodiscard]] NormalVector normal_vector(const StaticMeshTransform *transform,
                                         luisa::float3 value) noexcept {
  auto v = pack(value);
  if (transform) {
    const auto &e = transform->plan->world_to_object.elements;
    const auto component = [&](unsigned i) {
      return std::fma(e[i], v.x, std::fma(e[i+1], v.y, e[i+2]*v.z));
    };
    v = {component(0u), component(4u), component(8u)};
  }
  const float len = std::hypot(v.x, v.y, v.z);
  if (len == 0.f) { return {{0.f, 0.f, 1.f}, 0.f}; }
  return {{v.x / len, v.y / len, v.z / len}, len};
}

[[nodiscard]] packed_normal transform_static_normal(
    const Mat4f &world_to_object, luisa::float3 normal) noexcept {
  // Cycles' Mesh::apply_transform multiplies normals by the transpose of the
  // object inverse. Mat4f is column-major, so the columns of world_to_object
  // become the rows of the normal transform here.
  const auto &e = world_to_object.elements;
  return pack_transformed_geometry_normal(
      pack(normal), {{e[0u], e[1u], e[2u], 0.0f},
                      {e[4u], e[5u], e[6u], 0.0f},
                      {e[8u], e[9u], e[10u], 0.0f}});
}

[[nodiscard]] bool same_position(luisa::float3 actual,
                                 Vec3f expected) noexcept {
  return actual.x == expected.x && actual.y == expected.y &&
         actual.z == expected.z;
}

[[nodiscard]] AttributeElement
mesh_element(scene::MeshAttributeDomain domain) noexcept {
  using enum scene::MeshAttributeDomain;
  switch (domain) {
  case point:
    return ATTR_ELEMENT_VERTEX;
  case corner:
    return ATTR_ELEMENT_CORNER;
  case face:
    return ATTR_ELEMENT_FACE;
  }
  return ATTR_ELEMENT_NONE;
}

[[nodiscard]] AttributeElement upload_element(std::uint32_t domain) noexcept {
  switch (domain & attribute_domain_mask) {
  case attribute_domain_point:
    return ATTR_ELEMENT_VERTEX;
  case attribute_domain_corner:
    return ATTR_ELEMENT_CORNER;
  case attribute_domain_face:
    return ATTR_ELEMENT_FACE;
  default:
    return ATTR_ELEMENT_NONE;
  }
}

template <typename Destination, typename Source, typename Convert>
[[nodiscard]] std::vector<Destination> convert_values(const Source &source,
                                                      Convert &&convert) {
  std::vector<Destination> result;
  result.reserve(source.size());
  for (const auto &value : source) {
    result.emplace_back(convert(value));
  }
  return result;
}

[[nodiscard]] const AttributeUpload *
find_upload_attribute(const GeometryUpload &upload, std::uint64_t id) noexcept {
  const auto iter = std::ranges::find_if(
      upload.attributes,
      [id](const AttributeUpload &attribute) { return attribute.id == id; });
  return iter == upload.attributes.end() ? nullptr : &*iter;
}

void append_tangent(GeometryAttributeInput &input, TangentAttribute tangent,
                    GeometryAttributeSource source,
                    std::span<const luisa::float4> values) {
  if (!source.named_id) { source.standard = tangent.standard(); }
  if (tangent.sign) {
    source.type = NODE_ATTR_FLOAT;
    source.payload = convert_values<float>(
        values, [](luisa::float4 value) { return value.w; });
  } else {
    source.type = NODE_ATTR_FLOAT3;
    source.payload = convert_values<packed_float3>(
        values, [](luisa::float4 value) {
          return packed_float3{value.x, value.y, value.z};
        });
  }
  input.attributes.emplace_back(std::move(source));
}

void append_standard_tangents(GeometryAttributeInput &input, bool undisplaced,
                              std::span<const luisa::float4> values) {
  if (values.empty()) { return; }
  for (const bool sign : {false, true}) {
    append_tangent(input, {.layer = {}, .undisplaced = undisplaced, .sign = sign},
                   {.named_id = std::nullopt, .element = ATTR_ELEMENT_CORNER},
                   values);
  }
}

[[nodiscard]] std::span<const luisa::float4>
primary_tangents(const GeometryUpload &upload, bool undisplaced) noexcept {
  if (undisplaced && !upload.undisplaced_uv_tangents.empty()) {
    return upload.undisplaced_uv_tangents;
  }
  return upload.uv_tangents;
}

[[nodiscard]] bool requests_attribute(const GeometryAttributeInput &input,
                                      std::uint64_t id) noexcept {
  return std::ranges::find(input.requested_attributes, id) !=
         input.requested_attributes.end();
}

[[nodiscard]] bool has_ptx_extension_ci(std::string_view path) noexcept {
  if (path.size() < 4u) {
    return false;
  }
  const auto tail = path.substr(path.size() - 4u);
  return tail[0u] == '.' &&
         static_cast<char>(std::tolower(static_cast<unsigned char>(tail[1u]))) ==
             'p' &&
         static_cast<char>(std::tolower(static_cast<unsigned char>(tail[2u]))) ==
             't' &&
         static_cast<char>(std::tolower(static_cast<unsigned char>(tail[3u]))) ==
             'x';
}

[[nodiscard]] bool append_shader_requests(
    std::vector<std::uint64_t> &requests, std::set<std::uint64_t> &seen,
    scene::MaterialId material,
    const std::map<scene::MaterialId, std::uint32_t>
        &material_shader_indices,
    const CompiledShaderTable &compilation, std::string &diagnostic) {
  const auto shader = material_shader_indices.find(material);
  if (shader == material_shader_indices.end() ||
      shader->second >=
          compilation.shader_attribute_ids_in_request_order.size()) {
    diagnostic = "Cycles geometry references unavailable material " +
                 std::to_string(material.value);
    return false;
  }
  for (const auto id :
       compilation.shader_attribute_ids_in_request_order[shader->second]) {
    if (seen.emplace(id).second) {
      requests.emplace_back(id);
    }
  }
  return true;
}

template <typename Geometry>
[[nodiscard]] bool resolve_geometry_shader_slots(
    std::span<const GeometryInstanceUser> users, const Geometry &geometry,
    std::vector<scene::MaterialId> &resolved,
    std::string &diagnostic) {
  const auto effective_slots = [&](const scene::InstanceDesc &instance) {
    auto slots = geometry.material_slots;
    if (slots.size() < instance.material_overrides.size()) {
      slots.resize(instance.material_overrides.size());
    }
    for (auto i = std::size_t{}; i < instance.material_overrides.size(); ++i) {
      slots[i] = instance.material_overrides[i];
    }
    return slots;
  };

  bool has_user = false;
  for (const auto &user : users) {
    auto slots = effective_slots(*user.instance);
    if (!has_user) {
      resolved = std::move(slots);
      has_user = true;
      continue;
    }
    if (slots != resolved) {
      diagnostic = "Cycles geometry '" + geometry.name +
                   "' has object users with distinct used-shader arrays; "
                   "the source geometry must be split before native "
                   "tri_shader packing";
      return false;
    }
  }
  if (!has_user) {
    resolved = geometry.material_slots;
  }
  if (resolved.empty()) {
    diagnostic = "Cycles geometry '" + geometry.name +
                 "' has no default or object-resolved shader slot";
    return false;
  }
  return true;
}

[[nodiscard]] bool resolve_shader_index(
    scene::MaterialId material,
    const std::map<scene::MaterialId, std::uint32_t>
        &material_shader_indices,
    const CompiledShaderTable &compilation, std::uint32_t &shader,
    std::string &diagnostic) {
  const auto iter = material_shader_indices.find(material);
  if (iter == material_shader_indices.end() ||
      iter->second >= compilation.table.shader_count) {
    diagnostic = "Cycles primitive references unavailable material " +
                 std::to_string(material.value);
    return false;
  }
  if ((iter->second & ~shaders::identity::shader_mask) != 0u) {
    diagnostic = "Cycles material " + std::to_string(material.value) +
                 " has a shader index that overlaps shader decoration bits";
    return false;
  }
  shader = iter->second;
  return true;
}

template <typename Geometry>
[[nodiscard]] bool collect_geometry_requests(
    std::span<const GeometryInstanceUser> users, const Geometry &geometry,
    const std::map<scene::MaterialId, std::uint32_t>
        &material_shader_indices,
    const CompiledShaderTable &compilation,
    std::vector<std::uint64_t> &requests, std::string &diagnostic) {
  std::set<std::uint64_t> seen;
  for (const auto material : geometry.material_slots) {
    if (!append_shader_requests(requests, seen, material,
                                material_shader_indices, compilation,
                                diagnostic)) {
      return false;
    }
  }
  for (const auto &user : users) {
    for (const auto material : user.instance->material_overrides) {
      if (!append_shader_requests(requests, seen, material,
                                  material_shader_indices, compilation,
                                  diagnostic)) {
        return false;
      }
    }
  }
  return true;
}

[[nodiscard]] bool append_mesh_named_sources(
    GeometryAttributeInput &input, const scene::TriangleMeshDesc &geometry,
    const GeometryUpload &upload,
    const std::map<std::string, std::uint64_t, std::less<>> &named_ids,
    std::string &diagnostic) {
  for (const auto &[name, id] : named_ids) {
    if (!requests_attribute(input, id)) {
      continue;
    }
    if (const auto uv = geometry.uv_layers.find(name);
        uv != geometry.uv_layers.end()) {
      input.attributes.emplace_back(GeometryAttributeSource{
          .named_id = id,
          .element = mesh_element(uv->second.domain),
          .type = NODE_ATTR_FLOAT2,
          .payload = convert_values<packed_float2>(
              uv->second.values, [](Vec2f value) { return pack(value); })});
      continue;
    }
    if ((name == "st" || name == "st0") && upload.default_uv_available &&
        !upload.uv.empty()) {
      input.attributes.emplace_back(GeometryAttributeSource{
          .named_id = id,
          .element = (upload.attribute_domains & geometry_uv_corner) != 0u
                         ? ATTR_ELEMENT_CORNER
                         : ATTR_ELEMENT_VERTEX,
          .type = NODE_ATTR_FLOAT2,
          .payload = convert_values<packed_float2>(
              upload.uv, [](luisa::float2 value) {
                return packed_float2{value.x, value.y};
              })});
      continue;
    }
    if (const auto *bytes_map =
            scene::source_byte_color_attributes_of(geometry);
        bytes_map != nullptr) {
      if (const auto bytes = bytes_map->find(name); bytes != bytes_map->end()) {
        input.attributes.emplace_back(GeometryAttributeSource{
            .named_id = id,
            .element = ATTR_ELEMENT_CORNER_BYTE,
            .type = NODE_ATTR_RGBA,
            .payload = convert_values<uchar4>(
                bytes->second.values, [](const std::array<std::uint8_t, 4u> &v) {
                  return uchar4{v[0u], v[1u], v[2u], v[3u]};
                })});
        continue;
      }
    }
    if (const auto color = geometry.color_attributes.find(name);
        color != geometry.color_attributes.end()) {
      input.attributes.emplace_back(GeometryAttributeSource{
          .named_id = id,
          .element = mesh_element(color->second.domain),
          .type = NODE_ATTR_RGBA,
          .payload = convert_values<packed_float4>(
              color->second.values, [](Vec4f value) { return pack(value); })});
      continue;
    }
    if (const auto flt = geometry.float_attributes.find(name);
        flt != geometry.float_attributes.end()) {
      input.attributes.emplace_back(GeometryAttributeSource{
          .named_id = id,
          .element = mesh_element(flt->second.domain),
          .type = NODE_ATTR_FLOAT,
          .payload = flt->second.values});
      continue;
    }
    if (const auto flt2 = geometry.float2_attributes.find(name);
        flt2 != geometry.float2_attributes.end()) {
      input.attributes.emplace_back(GeometryAttributeSource{
          .named_id = id,
          .element = mesh_element(flt2->second.domain),
          .type = NODE_ATTR_FLOAT2,
          .payload = convert_values<packed_float2>(
              flt2->second.values, [](Vec2f value) { return pack(value); })});
      continue;
    }
    if (const auto flt3 = geometry.float3_attributes.find(name);
        flt3 != geometry.float3_attributes.end()) {
      input.attributes.emplace_back(GeometryAttributeSource{
          .named_id = id,
          .element = mesh_element(flt3->second.domain),
          .type = NODE_ATTR_FLOAT3,
          .payload = convert_values<packed_float3>(
              flt3->second.values, [](Vec3f value) { return pack(value); })});
      continue;
    }

    const auto tangent = TangentAttribute::parse(name);
    if (!tangent) { continue; }
    const auto layer = tangent->layer;
    auto element = ATTR_ELEMENT_CORNER;
    std::span<const luisa::float4> values;
    if (geometry.uv_layers.contains(layer)) {
      const auto source_id = tangent->undisplaced
          ? scene::uv_undisplaced_tangent_attribute_id(layer)
          : scene::uv_tangent_attribute_id(layer);
      const auto *attribute = find_upload_attribute(upload, source_id);
      if (attribute == nullptr || attribute->values.empty()) {
        diagnostic = "Cycles named tangent '" + name +
                     "' was requested but its post-displacement source is absent";
        return false;
      }
      if (upload_element(attribute->domain) != ATTR_ELEMENT_CORNER) {
        diagnostic = "Cycles named tangent '" + name +
                     "' is not stored on the corner domain";
        return false;
      }
      values = attribute->values;
    } else if ((layer == "st" || layer == "st0") && upload.default_uv_available) {
      values = primary_tangents(upload, tangent->undisplaced);
      if (values.empty()) { continue; }
      if ((upload.attribute_domains & geometry_uv_tangent_corner) == 0u) {
        element = ATTR_ELEMENT_VERTEX;
      }
    } else {
      continue;
    }
    append_tangent(input, *tangent, {.named_id = id, .element = element}, values);
  }
  return true;
}

[[nodiscard]] GeometryAttributeInput make_mesh_input(
    std::span<const GeometryInstanceUser> users,
    const scene::TriangleMeshDesc &geometry, const GeometryUpload &upload,
    std::uint32_t primitive_offset,
    const std::map<std::string, std::uint64_t, std::less<>> &named_ids,
    const std::map<scene::MaterialId, std::uint32_t>
        &material_shader_indices,
    const CompiledShaderTable &compilation,
    std::span<const std::uint8_t> shader_uses_ptex,
    const StaticMeshTransform *static_transform,
    GeometryPackingStats &packing_stats, std::string &diagnostic) {
  GeometryAttributeInput input;
  input.name = geometry.name;
  input.kind = GeometryAttributeKind::mesh;
  input.primitive_offset = primitive_offset;
  input.vertex_count = upload.positions.size();
  input.primitive_count = upload.triangles.size();
  input.corner_count = upload.triangles.size() * 3u;
  if (!collect_geometry_requests(users, geometry, material_shader_indices,
                                 compilation, input.requested_attributes,
                                 diagnostic)) {
    return {};
  }
  const auto material_uses_ptex = [&](scene::MaterialId mat) noexcept {
    const auto it = material_shader_indices.find(mat);
    return it != material_shader_indices.end() &&
           it->second < shader_uses_ptex.size() &&
           shader_uses_ptex[it->second] != 0u;
  };
  bool mesh_uses_ptex = false;
  for (const auto mat : geometry.material_slots) {
    if (material_uses_ptex(mat)) {
      mesh_uses_ptex = true;
      break;
    }
  }
  if (!mesh_uses_ptex) {
    for (const auto &user : users) {
      for (const auto mat : user.instance->material_overrides) {
        if (material_uses_ptex(mat)) {
          mesh_uses_ptex = true;
          break;
        }
      }
      if (mesh_uses_ptex) {
        break;
      }
    }
  }

  if (geometry.refinement) {
    // P/N, UV and the smooth frame live in the refinement pages. Register
    // typed descriptors, with no linear extent and no duplicate cage data.
    // The common attribute resolver still selects by shader request.
    if (static_transform || mesh_uses_ptex || !geometry.generated.values.empty()) {
      diagnostic = "Incompatible indexed surface attributes on " + geometry.name;
      return {};
    }
    input.vertex_count = input.primitive_count = input.corner_count = 0;
    input.primitive_offset = 0;
    const auto field = [&](AttributeStandard id, AttributeElement element, NodeAttributeType type,
                           GeometryAttributePayload data) {
      input.attributes.emplace_back(GeometryAttributeSource{
          .standard = id, .named_id = std::nullopt, .element = element,
          .type = type, .payload = std::move(data)});
    };
    field(ATTR_STD_POSITION, ATTR_ELEMENT_VERTEX, NODE_ATTR_FLOAT3, std::vector<packed_float3>{});
    field(ATTR_STD_VERTEX_NORMAL, ATTR_ELEMENT_VERTEX_NORMAL, NODE_ATTR_FLOAT3, std::vector<packed_normal>{});
    field(ATTR_STD_UV, ATTR_ELEMENT_VERTEX, NODE_ATTR_FLOAT2, std::vector<packed_float2>{});
    for (const auto id : {ATTR_STD_UV_TANGENT, ATTR_STD_UV_TANGENT_UNDISPLACED, ATTR_STD_GENERATED}) {
      field(id, ATTR_ELEMENT_VERTEX, NODE_ATTR_FLOAT3, std::vector<packed_float3>{});
    }
    for (const auto id : {ATTR_STD_UV_TANGENT_SIGN, ATTR_STD_UV_TANGENT_SIGN_UNDISPLACED}) {
      field(id, ATTR_ELEMENT_VERTEX, NODE_ATTR_FLOAT, std::vector<float>{});
    }
    if (requests_attribute(input, ATTR_STD_GENERATED_TRANSFORM)) {
      Mat4f mapping{};
      for (unsigned col = 0; col < 4; ++col) {
        for (unsigned row = 0; row < 4; ++row) {
          mapping.elements[4 * col + row] = upload.generated_transform[col][row];
        }
      }
      field(ATTR_STD_GENERATED_TRANSFORM, ATTR_ELEMENT_MESH, NODE_ATTR_MATRIX,
            std::vector<PackedTransform>{pack_transform(mapping)});
    }
    return input;
  }

  if (static_transform != nullptr) {
    if (upload.intersection_positions.size() !=
        upload.positions.size()) {
      diagnostic = "Cycles statically transformed mesh '" + geometry.name +
                   "' has no complete world-space intersection image";
      return {};
    }
    if (!upload.undisplaced_positions.empty() ||
        !upload.undisplaced_normals.empty() ||
        !upload.undisplaced_uv_tangents.empty()) {
      diagnostic = "Cycles statically transformed mesh '" + geometry.name +
                   "' also carries displacement-only attributes";
      return {};
    }
    for (auto i = std::size_t{}; i < upload.positions.size(); ++i) {
      const auto expected = core::transform::point(
          static_transform->instance->transform,
          Vec3f{upload.positions[i].x, upload.positions[i].y,
                upload.positions[i].z});
      if (!same_position(upload.intersection_positions[i], expected)) {
        diagnostic = "Cycles statically transformed mesh '" + geometry.name +
                     "' disagrees with its accelerator position image";
        return {};
      }
    }
  } else if (!upload.intersection_positions.empty()) {
    diagnostic = "Cycles object-space mesh '" + geometry.name +
                 "' unexpectedly carries a transformed intersection image";
    return {};
  }

  input.attributes.emplace_back(GeometryAttributeSource{
      .standard = ATTR_STD_POSITION,
      .named_id = std::nullopt,
      .element = ATTR_ELEMENT_VERTEX,
      .type = NODE_ATTR_FLOAT3,
      .payload = convert_values<packed_float3>(
          upload.positions, [static_transform](luisa::float3 value) {
            if (static_transform == nullptr) {
              return pack(value);
            }
            return pack(core::transform::point(
                static_transform->instance->transform,
                Vec3f{value.x, value.y, value.z}));
          })});

  const auto corner_normals =
      (upload.attribute_domains & geometry_normal_corner) != 0u;
  if (corner_normals) {
    ++packing_stats.corner_normal_meshes;
    packing_stats.corner_normal_corners += upload.normals.size();
  } else {
    ++packing_stats.vertex_normal_meshes;
    packing_stats.vertex_normal_verts += upload.normals.size();
  }
  input.attributes.emplace_back(GeometryAttributeSource{
      .standard =
          corner_normals ? ATTR_STD_CORNER_NORMAL : ATTR_STD_VERTEX_NORMAL,
      .named_id = std::nullopt,
      .element = corner_normals ? ATTR_ELEMENT_CORNER_NORMAL
                                : ATTR_ELEMENT_VERTEX_NORMAL,
      .type = NODE_ATTR_FLOAT3,
      .payload = convert_values<packed_normal>(
          upload.normals, [static_transform, &geometry](luisa::float3 value) {
            if (geometry.authoritative_vertex_normals) {
              return pack_geometry_normal(normal_vector(static_transform, value).direction);
            }
            return static_transform == nullptr
                                    ? pack_geometry_normal(pack(value))
                                    : transform_static_normal(
                                          static_transform->plan
                                              ->world_to_object,
                                          value);
          })});

  if (upload.default_uv_available) {
    input.attributes.emplace_back(GeometryAttributeSource{
        .standard = ATTR_STD_UV,
        .named_id = std::nullopt,
        .element = (upload.attribute_domains & geometry_uv_corner) != 0u
                       ? ATTR_ELEMENT_CORNER
                       : ATTR_ELEMENT_VERTEX,
        .type = NODE_ATTR_FLOAT2,
        .payload = convert_values<packed_float2>(
            upload.uv, [](luisa::float2 value) { return pack(value); })});
  }
  append_standard_tangents(input, false, upload.uv_tangents);
  // Cycles requests the ORIGINAL tangent IDs for Vector Displacement even in
  // bump-only materials. Without true displacement the current Mikk frame is
  // still the undisplaced frame, so expose the same immutable payload under
  // both standard IDs. A real displacement snapshot takes precedence.
  append_standard_tangents(input, true, primary_tangents(upload, true));

  const auto material_may_read_generated = [&](scene::MaterialId mat) noexcept {
    const auto it = material_shader_indices.find(mat);
    if (it == material_shader_indices.end() ||
        it->second >= compilation.shader_node_types_used.size()) {
      return true;
    }
    const auto &used = compilation.shader_node_types_used[it->second];
    return used[NODE_GEOMETRY] || used[NODE_GEOMETRY_DERIVATIVE] ||
           used[NODE_TEX_COORD] || used[NODE_TEX_COORD_DERIVATIVE] ||
           used[NODE_TANGENT] || used[NODE_TANGENT_DERIVATIVE] ||
           used[NODE_ATTR] || used[NODE_ATTR_DERIVATIVE] ||
           used[NODE_OSL_SCRIPT];
  };
  bool mesh_may_read_generated = false;
  for (const auto mat : geometry.material_slots) {
    if (material_may_read_generated(mat)) {
      mesh_may_read_generated = true;
      break;
    }
  }
  if (!mesh_may_read_generated) {
    for (const auto &user : users) {
      for (const auto mat : user.instance->material_overrides) {
        if (material_may_read_generated(mat)) {
          mesh_may_read_generated = true;
          break;
        }
      }
      if (mesh_may_read_generated) {
        break;
      }
    }
  }

  if (mesh_may_read_generated && requests_attribute(input, ATTR_STD_GENERATED) &&
      !upload.generated.empty()) {
    input.attributes.emplace_back(GeometryAttributeSource{
        .standard = ATTR_STD_GENERATED,
        .named_id = std::nullopt,
        .element = (upload.attribute_domains & geometry_generated_corner) != 0u
                       ? ATTR_ELEMENT_CORNER
                       : ATTR_ELEMENT_VERTEX,
        .type = NODE_ATTR_FLOAT3,
        .payload = convert_values<packed_float3>(
            upload.generated,
            [](luisa::float3 value) { return pack(value); })});
  }
  if (requests_attribute(input, ATTR_STD_GENERATED_TRANSFORM)) {
    const auto generated_transform = [&] {
      if (geometry.generated_transform) {
        return *geometry.generated_transform;
      }
      if (!geometry.positions.empty()) {
        return make_generated_coordinate_mapping(geometry).object_to_generated;
      }
      Mat4f mapping{};
      for (unsigned col = 0; col < 4; ++col) {
        for (unsigned row = 0; row < 4; ++row) {
          mapping.elements[4 * col + row] = upload.generated_transform[col][row];
        }
      }
      return mapping;
    }();
    input.attributes.emplace_back(GeometryAttributeSource{
        .standard = ATTR_STD_GENERATED_TRANSFORM,
        .named_id = std::nullopt,
        .element = ATTR_ELEMENT_MESH,
        .type = NODE_ATTR_MATRIX,
        .payload =
            std::vector<PackedTransform>{pack_transform(generated_transform)}});
  }
  if (!upload.triangle_random_per_island.empty() &&
      requests_attribute(input, ATTR_STD_RANDOM_PER_ISLAND)) {
    input.attributes.emplace_back(GeometryAttributeSource{
        .standard = ATTR_STD_RANDOM_PER_ISLAND,
        .named_id = std::nullopt,
        .element = ATTR_ELEMENT_FACE,
        .type = NODE_ATTR_FLOAT,
        .payload =
            std::vector<float>{upload.triangle_random_per_island.begin(),
                               upload.triangle_random_per_island.end()}});
  }
  if (mesh_uses_ptex && !upload.triangle_ptex_face_id.empty()) {
    const std::size_t n_tris = upload.triangle_ptex_face_id.size();
    bool can_compact_ptex =
        (upload.ptex_uv_corner.size() == n_tris * 3u);
    std::vector<float> compact_face_ids;
    if (can_compact_ptex) {
      compact_face_ids.reserve(n_tris);
      constexpr float kTol = 1.0e-5f;
      const auto near_uv = [](auto a, float bx, float by) noexcept {
        return std::fabs(a.x - bx) <= kTol &&
               std::fabs(a.y - by) <= kTol;
      };
      for (std::size_t t = 0u; t < n_tris; ++t) {
        const float raw_face = upload.triangle_ptex_face_id[t];
        const auto face_i =
            static_cast<std::int64_t>(std::llround(raw_face));
        if (!std::isfinite(raw_face) || raw_face < 0.0f || face_i < 0 ||
            face_i > 0x3ffffll ||
            std::fabs(raw_face - static_cast<float>(face_i)) > kTol) {
          can_compact_ptex = false;
          break;
        }
        const auto &uv0 = upload.ptex_uv_corner[t * 3u + 0u];
        const auto &uv1 = upload.ptex_uv_corner[t * 3u + 1u];
        const auto &uv2 = upload.ptex_uv_corner[t * 3u + 2u];
        std::uint32_t encoded_bits = 0u;
        bool matched = false;

        // Case A: non-quad triangles ((0,0),(1,0),(0.5,1)), swapped, or zeroed padding.
        if (near_uv(uv0, 0.0f, 0.0f)) {
          std::uint32_t scode = 4u;
          if (near_uv(uv1, 1.0f, 0.0f) && near_uv(uv2, 0.5f, 1.0f)) {
            scode = 0u;
          } else if (near_uv(uv1, 0.5f, 1.0f) && near_uv(uv2, 1.0f, 0.0f)) {
            scode = 1u;
          } else if (near_uv(uv1, 0.0f, 0.0f) && near_uv(uv2, 0.0f, 0.0f)) {
            scode = 2u;
          }
          if (scode < 3u) {
            encoded_bits = 0x20000000u | (1u << 28u) |
                           (static_cast<std::uint32_t>(face_i) << 10u) |
                           scode;
            matched = true;
          }
        }

        // Case B: dyadic quad sub-tiles for subdiv levels L = 0..3.
        if (!matched) {
          for (std::uint32_t level = 0u; level <= 3u && !matched; ++level) {
            const std::uint32_t dim = 1u << level;
            const float step = 1.0f / static_cast<float>(dim);
            const auto ix = static_cast<std::int64_t>(std::llround(
                static_cast<double>(uv0.x) * static_cast<double>(dim)));
            const auto iy = static_cast<std::int64_t>(std::llround(
                static_cast<double>(uv0.y) * static_cast<double>(dim)));
            if (ix < 0 || ix >= static_cast<std::int64_t>(dim) ||
                iy < 0 || iy >= static_cast<std::int64_t>(dim)) {
              continue;
            }
            const float u0 = static_cast<float>(ix) * step;
            const float v0 = static_cast<float>(iy) * step;
            if (!near_uv(uv0, u0, v0)) {
              continue;
            }
            const float u1 = static_cast<float>(ix + 1) * step;
            const float v1 = static_cast<float>(iy + 1) * step;
            std::uint32_t code = 4u;
            if (near_uv(uv1, u1, v0) && near_uv(uv2, u1, v1)) {
              code = 0u;
            } else if (near_uv(uv1, u1, v1) && near_uv(uv2, u0, v1)) {
              code = 1u;
            } else if (near_uv(uv1, u1, v1) && near_uv(uv2, u1, v0)) {
              code = 2u;
            } else if (near_uv(uv1, u0, v1) && near_uv(uv2, u1, v1)) {
              code = 3u;
            }
            if (code < 4u) {
              encoded_bits = 0x20000000u |
                             (static_cast<std::uint32_t>(face_i) << 10u) |
                             (level << 8u) |
                             (static_cast<std::uint32_t>(iy) << 5u) |
                             (static_cast<std::uint32_t>(ix) << 2u) | code;
              matched = true;
            }
          }
        }

        if (!matched) {
          can_compact_ptex = false;
          break;
        }
        compact_face_ids.push_back(std::bit_cast<float>(encoded_bits));
      }
    }
    if (can_compact_ptex) {
      ++packing_stats.compact_ptex_meshes;
      packing_stats.compact_ptex_tris += n_tris;
      input.attributes.emplace_back(GeometryAttributeSource{
          .standard = ATTR_STD_PTEX_FACE_ID,
          .named_id = std::nullopt,
          .element = ATTR_ELEMENT_FACE,
          .type = NODE_ATTR_FLOAT,
          .payload = std::move(compact_face_ids)});
    } else {
      ++packing_stats.fallback_ptex_meshes;
      packing_stats.fallback_ptex_tris += n_tris;
      input.attributes.emplace_back(GeometryAttributeSource{
          .standard = ATTR_STD_PTEX_FACE_ID,
          .named_id = std::nullopt,
          .element = ATTR_ELEMENT_FACE,
          .type = NODE_ATTR_FLOAT,
          .payload =
              std::vector<float>{upload.triangle_ptex_face_id.begin(),
                                 upload.triangle_ptex_face_id.end()}});
      if (!upload.ptex_uv_corner.empty()) {
        std::vector<packed_float2> packed;
        packed.reserve(upload.ptex_uv_corner.size());
        for (const auto &v : upload.ptex_uv_corner) {
          packed.emplace_back(packed_float2{v.x, v.y});
        }
        input.attributes.emplace_back(GeometryAttributeSource{
            .standard = ATTR_STD_PTEX_UV,
            .named_id = std::nullopt,
            .element = ATTR_ELEMENT_CORNER,
            .type = NODE_ATTR_FLOAT2,
            .payload = std::move(packed)});
      }
    }
  }

  if (!upload.undisplaced_positions.empty()) {
    input.attributes.emplace_back(GeometryAttributeSource{
        .standard = ATTR_STD_POSITION_UNDISPLACED,
        .named_id = std::nullopt,
        .element = ATTR_ELEMENT_VERTEX,
        .type = NODE_ATTR_FLOAT3,
        .payload = convert_values<packed_float3>(
            upload.undisplaced_positions,
            [](luisa::float3 value) { return pack(value); })});
  }
  if (!upload.undisplaced_normals.empty()) {
    input.attributes.emplace_back(GeometryAttributeSource{
        .standard = ATTR_STD_NORMAL_UNDISPLACED,
        .named_id = std::nullopt,
        .element = corner_normals ? ATTR_ELEMENT_CORNER_NORMAL
                                  : ATTR_ELEMENT_VERTEX_NORMAL,
        .type = NODE_ATTR_FLOAT3,
        .payload = convert_values<packed_normal>(
            upload.undisplaced_normals, [](luisa::float3 value) {
              return pack_geometry_normal(pack(value));
            })});
  }
  if (geometry.default_color_attribute) {
    const auto &name = *geometry.default_color_attribute;
    const auto *bytes_map =
        scene::source_byte_color_attributes_of(geometry);
    if (bytes_map != nullptr && bytes_map->contains(name)) {
      const auto &bytes = bytes_map->at(name);
      input.attributes.emplace_back(GeometryAttributeSource{
          .standard = ATTR_STD_VERTEX_COLOR,
          .named_id = std::nullopt,
          .element = ATTR_ELEMENT_CORNER_BYTE,
          .type = NODE_ATTR_RGBA,
          .payload = convert_values<uchar4>(
              bytes.values, [](const std::array<std::uint8_t, 4u> &v) {
                return uchar4{v[0u], v[1u], v[2u], v[3u]};
              })});
    } else if (const auto color = geometry.color_attributes.find(name);
               color != geometry.color_attributes.end()) {
      input.attributes.emplace_back(GeometryAttributeSource{
          .standard = ATTR_STD_VERTEX_COLOR,
          .named_id = std::nullopt,
          .element = mesh_element(color->second.domain),
          .type = NODE_ATTR_RGBA,
          .payload = convert_values<packed_float4>(
              color->second.values, [](Vec4f value) { return pack(value); })});
    }
  }

  const auto pointiness =
      find_upload_attribute(upload, scene::pointiness_attribute_id);
  if (pointiness != nullptr) {
    input.attributes.emplace_back(GeometryAttributeSource{
        .standard = ATTR_STD_POINTINESS,
        .named_id = std::nullopt,
        .element = upload_element(pointiness->domain),
        .type = NODE_ATTR_FLOAT,
        .payload = convert_values<float>(
            pointiness->values, [](luisa::float4 value) { return value.x; })});
  }
  if (!append_mesh_named_sources(input, geometry, upload, named_ids,
                                 diagnostic)) {
    return {};
  }
  return input;
}

[[nodiscard]] bool append_mesh_volume_grid_sources(
    GeometryAttributeInput &input,
    const scene::TriangleMeshDesc &geometry,
    const std::map<std::string, std::uint64_t, std::less<>> &named_ids,
    GeometrySceneImage &result,
    scene::GeometryId geometry_id,
    std::string &diagnostic) {
  if (geometry.volume_grids.empty()) {
    return true;
  }
  std::set<AttributeStandard> emitted_std;
  std::set<std::uint64_t> emitted_named;
  bool any_emitted = false;
  for (const auto &grid : geometry.volume_grids) {
    const bool cloud = grid.format == scene::VolumeGridFormat::procedural_cloud;
    constexpr auto parameters = shaders::cloud::parameter_count;
    if (cloud && grid.payload.size() != parameters * sizeof(float)) {
      diagnostic = "malformed procedural cloud parameters";
      return false;
    }
    if (!cloud && (grid.format != scene::VolumeGridFormat::dense_float32 ||
                   grid.payload.size() < 16u)) {
      continue;
    }
    // A zero-width grid is reserved for the analytic evaluator. Its data
    // offset references the field parameters and permutation, not samples.
    std::uint32_t header[4]{};
    if (!cloud) { std::memcpy(header, grid.payload.data(), 16u); }
    const std::uint32_t dim_x = header[0u];
    const std::uint32_t dim_y = header[1u];
    const std::uint32_t dim_z = header[2u];
    if (!cloud && (dim_x == 0u || dim_y == 0u || dim_z == 0u)) {
      continue;
    }
    const std::size_t voxel_count = cloud
        ? parameters + shaders::cloud::permutation.size()
        : static_cast<std::size_t>(dim_x) * dim_y * dim_z;
    if (!cloud && grid.payload.size() != 16u + voxel_count * sizeof(float)) {
      diagnostic = "Cycles volume grid '" + grid.name +
                   "' dense_float32 payload size mismatch";
      return false;
    }

    const auto std_attr = attribute_standard_from_name(grid.name);
    const bool want_std =
        std_attr != ATTR_STD_NONE &&
        requests_attribute(input, static_cast<std::uint64_t>(std_attr)) &&
        !emitted_std.contains(std_attr);
    std::optional<std::uint64_t> named_id;
    if (const auto nit = named_ids.find(grid.name); nit != named_ids.end()) {
      if (requests_attribute(input, nit->second) &&
          !emitted_named.contains(nit->second)) {
        named_id = nit->second;
      }
    }
    if (!want_std && !named_id) {
      continue;
    }

    const std::size_t data_offset = result.volume_voxel_data.size();
    if (result.volume_grids.size() >
            static_cast<std::size_t>(std::numeric_limits<std::int32_t>::max()) ||
        data_offset + voxel_count >
            static_cast<std::size_t>(std::numeric_limits<std::uint32_t>::max())) {
      diagnostic = "Cycles GPU dense volume buffer exceeds 32-bit offset limit";
      return false;
    }

    const auto slot = static_cast<std::uint32_t>(result.volume_grids.size());
    const float ext_x = grid.bounds_max.x - grid.bounds_min.x;
    const float ext_y = grid.bounds_max.y - grid.bounds_min.y;
    const float ext_z = grid.bounds_max.z - grid.bounds_min.z;
    result.volume_grids.push_back(VolumeGridGpu{
        .bounds_min_pad = {grid.bounds_min.x, grid.bounds_min.y,
                           grid.bounds_min.z, 0.0f},
        .bounds_inv_extent_pad = {
            ext_x > 1.0e-7f ? (1.0f / ext_x) : 0.0f,
            ext_y > 1.0e-7f ? (1.0f / ext_y) : 0.0f,
            ext_z > 1.0e-7f ? (1.0f / ext_z) : 0.0f,
            0.0f},
        .data_offset = static_cast<luisa::uint>(data_offset),
        .dim_x = dim_x,
        .dim_y = dim_y,
        .dim_z = dim_z});
    result.volume_voxel_data.resize(data_offset + voxel_count);
    auto *dst = result.volume_voxel_data.data() + data_offset;
    if (cloud) {
      std::memcpy(dst, grid.payload.data(), parameters * sizeof(float));
      std::copy(shaders::cloud::permutation.begin(), shaders::cloud::permutation.end(),
                dst + parameters);
    } else {
      std::memcpy(dst, grid.payload.data() + 16u, voxel_count * sizeof(float));
    }

    if (want_std) {
      emitted_std.insert(std_attr);
    }
    if (named_id) {
      emitted_named.insert(*named_id);
    }
    input.attributes.emplace_back(GeometryAttributeSource{
        .standard = want_std ? std_attr : ATTR_STD_NONE,
        .named_id = named_id,
        .element = ATTR_ELEMENT_VOXEL,
        .type = NODE_ATTR_FLOAT,
        .payload = VoxelAttributeHandle{.slot = slot}});
    any_emitted = true;
  }
  if (any_emitted) {
    result.volume_attribute_geometries.insert(geometry_id.value);
  }
  return true;
}

[[nodiscard]] GeometryAttributeInput make_curve_input(
    std::span<const GeometryInstanceUser> users,
    const scene::CurveGeometryDesc &geometry, std::uint32_t curve_offset,
    const std::map<std::string, std::uint64_t, std::less<>> &named_ids,
    const std::map<scene::MaterialId, std::uint32_t>
        &material_shader_indices,
    const CompiledShaderTable &compilation, std::string &diagnostic) {
  GeometryAttributeInput input;
  input.name = geometry.name;
  input.kind = GeometryAttributeKind::hair;
  input.primitive_offset = curve_offset;
  input.curve_count = geometry.curve_first_key.size();
  input.key_count = geometry.keys.size();
  if (!collect_geometry_requests(users, geometry, material_shader_indices,
                                 compilation, input.requested_attributes,
                                 diagnostic)) {
    return {};
  }
  const auto curve_values = [&](const auto &source, auto convert, bool cubic = true) {
    using T = decltype(convert(source.front()));
    auto payload = convert_values<T>(source, convert);
    if (cubic && geometry.basis == scene::CurveBasis::bezier_spans) {
      bezier_to_cardinal(payload);
    }
    return payload;
  };
  input.attributes.emplace_back(GeometryAttributeSource{
      .standard = ATTR_STD_POSITION,
      .named_id = std::nullopt,
      .element = ATTR_ELEMENT_CURVE_KEY,
      .type = NODE_ATTR_FLOAT3,
      .payload = curve_values(geometry.keys, [](Vec4f value) {
        return packed_float3{value.x, value.y, value.z};
      })});
  input.attributes.emplace_back(GeometryAttributeSource{
      .standard = ATTR_STD_RADIUS,
      .named_id = std::nullopt,
      .element = ATTR_ELEMENT_CURVE_KEY,
      .type = NODE_ATTR_FLOAT,
      .payload = curve_values(geometry.keys, [](Vec4f value) { return value.w; })});
  if (geometry.default_uv_layer) {
    const auto uv = geometry.uv_layers.find(*geometry.default_uv_layer);
    if (uv != geometry.uv_layers.end()) {
      input.attributes.emplace_back(GeometryAttributeSource{
          .standard = ATTR_STD_UV,
          .named_id = std::nullopt,
          .element = ATTR_ELEMENT_CURVE,
          .type = NODE_ATTR_FLOAT2,
          .payload = convert_values<packed_float2>(
              uv->second, [](Vec2f value) { return pack(value); })});
    }
  }
  for (const auto &[name, layer] : geometry.key_uv_layers) {
    const bool active = geometry.default_uv_layer == name;
    const auto named = named_ids.find(name);
    const bool named_used = named != named_ids.end() &&
                            requests_attribute(input, named->second);
    if (!named_used && !(active && requests_attribute(input, ATTR_STD_UV))) {
      continue;
    }
    auto element = ATTR_ELEMENT_CURVE_KEY;
    const bool cubic = layer.interpolation == scene::CurveKeyUvLayer::Interpolation::basis &&
                       geometry.basis != scene::CurveBasis::linear &&
                       geometry.shape != scene::CurveShape::thick_linear;
    if (cubic) {
      const auto qualifier = scene::curve_basis_is_bspline(geometry.basis)
                                 ? ATTR_ELEMENT_IS_BSPLINE
                                 : ATTR_ELEMENT_IS_CATMULL_ROM;
      element = static_cast<AttributeElement>(element | qualifier);
    }
    input.attributes.emplace_back(GeometryAttributeSource{
        .standard = active ? ATTR_STD_UV : ATTR_STD_NONE,
        .named_id = named_used ? std::optional{named->second} : std::nullopt,
        .element = element,
        .type = NODE_ATTR_FLOAT2,
        .payload = curve_values(layer.values, [](Vec2f value) { return pack(value); }, cubic)});
  }
  if (!geometry.intercept.empty()) {
    input.attributes.emplace_back(
        GeometryAttributeSource{.standard = ATTR_STD_CURVE_INTERCEPT,
                                .named_id = std::nullopt,
                                .element = ATTR_ELEMENT_CURVE_KEY,
                                .type = NODE_ATTR_FLOAT,
                                .payload = geometry.intercept});
  }
  if (!geometry.length.empty()) {
    input.attributes.emplace_back(
        GeometryAttributeSource{.standard = ATTR_STD_CURVE_LENGTH,
                                .named_id = std::nullopt,
                                .element = ATTR_ELEMENT_CURVE,
                                .type = NODE_ATTR_FLOAT,
                                .payload = geometry.length});
  }
  if (!geometry.random.empty()) {
    input.attributes.emplace_back(
        GeometryAttributeSource{.standard = ATTR_STD_CURVE_RANDOM,
                                .named_id = std::nullopt,
                                .element = ATTR_ELEMENT_CURVE,
                                .type = NODE_ATTR_FLOAT,
                                .payload = geometry.random});
  }
  for (const auto &[name, id] : named_ids) {
    if (!requests_attribute(input, id)) {
      continue;
    }
    if (const auto uv = geometry.uv_layers.find(name);
        uv != geometry.uv_layers.end()) {
      input.attributes.emplace_back(GeometryAttributeSource{
          .named_id = id,
          .element = ATTR_ELEMENT_CURVE,
          .type = NODE_ATTR_FLOAT2,
          .payload = convert_values<packed_float2>(
              uv->second, [](Vec2f value) { return pack(value); })});
    } else if (const auto color = geometry.color_attributes.find(name);
               color != geometry.color_attributes.end()) {
      input.attributes.emplace_back(GeometryAttributeSource{
          .named_id = id,
          .element = ATTR_ELEMENT_CURVE,
          .type = NODE_ATTR_RGBA,
          .payload = convert_values<packed_float4>(
              color->second, [](Vec4f value) { return pack(value); })});
    } else if (const auto scalar = geometry.float_attributes.find(name);
               scalar != geometry.float_attributes.end()) {
      const auto &attribute = scalar->second;
      input.attributes.emplace_back(GeometryAttributeSource{
          .named_id = id,
          .element = attribute.domain == scene::CurveFloatAttribute::Domain::key
                         ? ATTR_ELEMENT_CURVE_KEY
                         : ATTR_ELEMENT_CURVE,
          .type = NODE_ATTR_FLOAT,
          .payload = attribute.values});
    }
  }
  return input;
}

[[nodiscard]] bool checked_resize(std::size_t offset, std::size_t count,
                                  std::size_t &extent) noexcept {
  if (count > std::numeric_limits<std::size_t>::max() - offset) {
    return false;
  }
  extent = std::max(extent, offset + count);
  return true;
}

} // namespace

GeometrySceneImage build_geometry_scene_image(
    const scene::SceneSnapshot &snapshot,
    const CompiledShaderTable &compilation,
    const std::map<scene::MaterialId, std::uint32_t>
        &material_shader_indices,
    const ObjectIdentityPlan &object_identities,
    std::span<const InstanceIntersectionPlan> intersection_plans,
    std::span<const GeometryUpload> mesh_uploads,
    const std::map<scene::GeometryId, std::uint32_t>
        &resource_geometry_indices,
    const std::map<scene::GeometryId, std::uint32_t>
        &triangle_primitive_offsets,
    const std::map<scene::GeometryId, std::uint32_t>
        &curve_primitive_offsets,
    std::span<GeometryUpload> release_uploads,
    scene::SceneSnapshot *mutable_snapshot) {
  if (!compilation.table.valid) {
    return reject("Cycles geometry image received an invalid shader table");
  }
  if (!object_identities.valid) {
    return reject("Cycles geometry image received an invalid object domain");
  }
  if (intersection_plans.size() != snapshot.instances.size()) {
    return reject("Cycles geometry image received an intersection plan with "
                  "the wrong instance extent");
  }
  std::map<std::string, std::uint64_t, std::less<>> named_ids;
  for (const auto &[name, id] : compilation.named_attributes) {
    if (!named_ids.emplace(name, id).second) {
      return reject("Cycles named attribute table contains duplicate name '" +
                    name + "'");
    }
  }

  std::map<scene::GeometryId, std::uint32_t> first_object;
  std::map<scene::GeometryId, std::size_t> geometry_users;
  std::map<scene::GeometryId, StaticMeshTransform> static_mesh_transforms;
  std::unordered_map<std::uint64_t, std::vector<GeometryInstanceUser>>
      instances_by_geometry;
  auto plan_index = std::size_t{};
  for (const auto &[instance_id, instance] : snapshot.instances) {
    const auto &intersection_plan = intersection_plans[plan_index++];
    if (intersection_plan.instance != instance_id) {
      return reject("Cycles geometry image received an intersection plan in "
                    "the wrong instance order");
    }
    if (intersection_plan.world_to_object !=
        core::transform::inverse_affine_by_division(instance.transform)) {
      return reject("Cycles geometry image received an intersection plan "
                    "whose inverse transform is inconsistent");
    }
    const auto geometry_kind_count =
        static_cast<std::uint32_t>(
            snapshot.geometries.contains(instance.geometry)) +
        static_cast<std::uint32_t>(
            snapshot.curve_geometries.contains(instance.geometry));
    if (geometry_kind_count != 1u) {
      return reject("Cycles geometry image requires each instance to resolve "
                    "exactly one geometry kind");
    }
    ++geometry_users[instance.geometry];
    if (intersection_plan.transform_applied) {
      if (!snapshot.geometries.contains(instance.geometry)) {
        return reject("Cycles intersection plan applies a static transform to "
                      "a non-mesh geometry");
      }
      if (!static_mesh_transforms
               .emplace(instance.geometry,
                        StaticMeshTransform{.instance = &instance,
                                            .plan = &intersection_plan})
               .second) {
        return reject("Cycles intersection plan applies one mesh transform "
                      "more than once");
      }
    }
    const auto object = object_identities.instance_indices.find(instance_id);
    if (object == object_identities.instance_indices.end()) {
      return reject("Cycles geometry image cannot resolve an instance object");
    }
    instances_by_geometry[instance.geometry.value].emplace_back(
        GeometryInstanceUser{.object_index = object->second,
                             .instance = &instance});
    auto [iter, inserted] =
        first_object.emplace(instance.geometry, object->second);
    if (!inserted) {
      iter->second = std::min(iter->second, object->second);
    }
  }
  for (auto &[geom_id, users] : instances_by_geometry) {
    static_cast<void>(geom_id);
    std::ranges::sort(users, [](const GeometryInstanceUser &lhs,
                                const GeometryInstanceUser &rhs) {
      return lhs.object_index < rhs.object_index;
    });
  }
  const auto lookup_users = [&](scene::GeometryId id)
      -> std::span<const GeometryInstanceUser> {
    if (const auto iter = instances_by_geometry.find(id.value);
        iter != instances_by_geometry.end()) {
      return iter->second;
    }
    return {};
  };
  for (const auto &[geometry, transform] : static_mesh_transforms) {
    static_cast<void>(transform);
    if (geometry_users.at(geometry) != 1u) {
      return reject("Cycles intersection plan applies a transform to shared "
                    "mesh geometry");
    }
  }

  std::vector<OrderedGeometry> order;
  order.reserve(snapshot.geometries.size() + snapshot.curve_geometries.size() +
                snapshot.lights.size() +
                (object_identities.background_index ? 1u : 0u));
  auto unowned_order =
      static_cast<std::uint64_t>(object_identities.object_count);
  const auto append_geometry = [&](scene::GeometryId id,
                                   OrderedGeometryKind kind) {
    const auto owner = first_object.find(id);
    order.emplace_back(OrderedGeometry{
        .order = owner == first_object.end() ? unowned_order++ : owner->second,
        .kind = kind,
        .id = id.value});
  };
  for (const auto &[id, geometry] : snapshot.geometries) {
    static_cast<void>(geometry);
    append_geometry(id, OrderedGeometryKind::mesh);
  }
  for (const auto &[id, geometry] : snapshot.curve_geometries) {
    static_cast<void>(geometry);
    append_geometry(id, OrderedGeometryKind::curve);
  }
  for (const auto &[id, light] : snapshot.lights) {
    static_cast<void>(light);
    const auto object = object_identities.light_indices.find(id);
    if (object == object_identities.light_indices.end()) {
      return reject("Cycles geometry image cannot resolve a light object");
    }
    order.emplace_back(OrderedGeometry{.order = object->second,
                                       .kind = OrderedGeometryKind::light,
                                       .id = id.value});
  }
  if (object_identities.background_index) {
    order.emplace_back(
        OrderedGeometry{.order = *object_identities.background_index,
                        .kind = OrderedGeometryKind::background,
                        .id = 0u});
  }
  std::ranges::sort(order,
                    [](const OrderedGeometry &lhs, const OrderedGeometry &rhs) {
                      return std::tuple{lhs.order, lhs.kind, lhs.id} <
                             std::tuple{rhs.order, rhs.kind, rhs.id};
                    });

  std::unordered_set<std::uint64_t> ptex_image_ids;
  for (const auto &[img_id, img] : snapshot.images) {
    if (img.source_format == "ptex" || has_ptx_extension_ci(img.source_path)) {
      ptex_image_ids.insert(img_id.value);
    }
  }
  std::vector<std::uint8_t> shader_uses_ptex(
      compilation.table.shader_count, 0u);
  if (!ptex_image_ids.empty()) {
    for (std::uint32_t s = 0u; s < compilation.table.shader_count; ++s) {
      const std::array<std::uint32_t, 1u> one_shader{s};
      const auto surf_imgs = compilation.image_ids(one_shader, SHADER_TYPE_SURFACE);
      const auto disp_imgs = compilation.image_ids(one_shader, SHADER_TYPE_DISPLACEMENT);
      bool uses_ptex = false;
      for (const auto img_id : surf_imgs) {
        if (ptex_image_ids.contains(img_id.value)) {
          uses_ptex = true;
          break;
        }
      }
      if (!uses_ptex) {
        for (const auto img_id : disp_imgs) {
          if (ptex_image_ids.contains(img_id.value)) {
            uses_ptex = true;
            break;
          }
        }
      }
      if (uses_ptex) {
        shader_uses_ptex[s] = 1u;
      }
    }
  }

  using Clock = std::chrono::steady_clock;
  const auto input_begin = Clock::now();
  const auto *parallel_env = std::getenv("PSYCLES_PARALLEL_COMPILE");
  const bool parallel = parallel_env && std::string_view{parallel_env} == "1";
  if (!order.empty() && order.size() - 1u > std::numeric_limits<std::uint32_t>::max()) {
    return reject("Cycles geometry image exceeds the uint32 geometry domain");
  }
  const auto *fast_env = std::getenv("PSYCLES_FAST_SVM_GEOMETRY");
  const bool fast = fast_env && std::string_view{fast_env} == "1";

  GeometrySceneImage result;
  result.attributes.geometries.reserve(order.size());
  if (fast) {
    std::size_t keys = 0;
    for (const auto &[id, curve] : snapshot.curve_geometries) {
      static_cast<void>(id);
      const auto k = curve.keys.size();
      if (k > result.attributes.curve_keys.max_size() - keys) {
        keys = 0;
        break;
      }
      keys += k;
    }
    if (keys) {
      result.attributes.curve_keys.reserve(keys);
    }
  }

  GeometryPackingStats packing_stats{};
  // Stream finalized geometry inputs in small batches straight into
  // `result.attributes`, releasing per-mesh shading upload storage and owned
  // snapshot attribute arrays as each prototype finishes packing.
  struct InputStatus {
    std::string diagnostic;
    GeometryPackingStats stats{};
    std::thread::id worker;
  };
  const auto release_vec = [](auto &vec) {
    std::remove_reference_t<decltype(vec)>{}.swap(vec);
  };
  const auto batch_size = parallel ? 32u : 1u;
  std::vector<GeometryAttributeInput> batch_inputs(
      std::min<std::size_t>(order.size(), batch_size));
  std::vector<InputStatus> statuses(batch_inputs.size());
  const auto make_input = [&](std::size_t order_index,
                              GeometryAttributeInput &input,
                              InputStatus &status) {
    const auto item = order[order_index];
    input = {};
    status = {};
    auto &diagnostic = status.diagnostic;
    status.worker = std::this_thread::get_id();
    switch (item.kind) {
    case OrderedGeometryKind::mesh: {
      const scene::GeometryId id{item.id};
      const auto resource = resource_geometry_indices.find(id);
      const auto primitive = triangle_primitive_offsets.find(id);
      if (resource == resource_geometry_indices.end() ||
          resource->second >= mesh_uploads.size() ||
          primitive == triangle_primitive_offsets.end()) {
        diagnostic = "Cycles mesh geometry " + std::to_string(id.value) +
                     " has no finalized post-displacement upload";
        return;
      }
      const auto static_transform_iter = static_mesh_transforms.find(id);
      const auto *const static_transform =
          static_transform_iter == static_mesh_transforms.end()
              ? nullptr
              : &static_transform_iter->second;
      input = make_mesh_input(
          lookup_users(id), snapshot.geometries.at(id),
          mesh_uploads[resource->second], primitive->second, named_ids,
          material_shader_indices, compilation, shader_uses_ptex,
          static_transform, status.stats, diagnostic);
      break;
    }
    case OrderedGeometryKind::curve: {
      const scene::GeometryId id{item.id};
      const auto primitive = curve_primitive_offsets.find(id);
      if (primitive == curve_primitive_offsets.end()) {
        diagnostic = "Cycles curve geometry " + std::to_string(id.value) +
                     " has no finalized primitive offset";
        return;
      }
      input = make_curve_input(
          lookup_users(id), snapshot.curve_geometries.at(id), primitive->second,
          named_ids, material_shader_indices, compilation,
          diagnostic);
      break;
    }
    case OrderedGeometryKind::light: {
      const scene::LightId id{item.id};
      const auto &light = snapshot.lights.at(id);
      input.name = light.name;
      input.kind = GeometryAttributeKind::light;
      if (light.shader) {
        std::set<std::uint64_t> seen;
        if (!append_shader_requests(input.requested_attributes, seen,
                                    *light.shader, material_shader_indices,
                                    compilation, diagnostic)) {
          return;
        }
      }
      break;
    }
    case OrderedGeometryKind::background: {
      input.name = "Cycles background light";
      input.kind = GeometryAttributeKind::light;
      if (snapshot.world_shader) {
        std::set<std::uint64_t> seen;
        if (!append_shader_requests(
                input.requested_attributes, seen, *snapshot.world_shader,
                material_shader_indices, compilation, diagnostic)) {
          return;
        }
      }
      break;
    }
    }
  };
  std::unordered_set<std::thread::id> input_workers;
  Clock::duration attr_duration{};
  for (std::size_t base = 0; base < order.size(); base += batch_size) {
    const auto count = std::min(batch_inputs.size(), order.size() - base);
    const auto prepare = [&](std::size_t i) {
      make_input(base + i, batch_inputs[i], statuses[i]);
    };
    if (parallel) psycles::parallel_for(count, prepare);
    else prepare(0);
    for (std::size_t i = 0; i < count; ++i) {
      auto &status = statuses[i];
      auto &diagnostic = status.diagnostic;
      if (!diagnostic.empty()) return reject(std::move(diagnostic));
      packing_stats.merge(status.stats);
      status.stats = {};
      input_workers.insert(status.worker);
      const auto item = order[base + i];
      const auto image_index = static_cast<std::uint32_t>(base + i);
      if (item.kind == OrderedGeometryKind::light) {
        result.light_attribute_geometry_indices.emplace(scene::LightId{item.id}, image_index);
      } else if (item.kind == OrderedGeometryKind::background) {
        result.background_attribute_geometry_index = image_index;
      } else {
        const scene::GeometryId id{item.id};
        if (item.kind == OrderedGeometryKind::mesh &&
            !append_mesh_volume_grid_sources(batch_inputs[i], snapshot.geometries.at(id),
                                             named_ids, result, id, diagnostic)) {
          return reject(std::move(diagnostic));
        }
        result.attribute_geometry_indices.emplace(id, image_index);
      }
      const auto attr_step_begin = Clock::now();
      std::string append_diag;
      if (!append_geometry_attribute_input(
              result.attributes, std::move(batch_inputs[i]), append_diag)) {
        return reject(std::move(append_diag));
      }
      attr_duration += Clock::now() - attr_step_begin;
      if (item.kind == OrderedGeometryKind::mesh) {
        const scene::GeometryId id{item.id};
        const auto &mesh = snapshot.geometries.at(id);
        if (!release_uploads.empty()) {
          const auto resource = resource_geometry_indices.find(id);
          if (resource != resource_geometry_indices.end() &&
              resource->second < release_uploads.size()) {
            auto &upload = release_uploads[resource->second];
            if (!mesh.authoritative_vertex_normals) {
              release_vec(upload.normals);
            }
            release_vec(upload.uv);
            release_vec(upload.uv_tangents);
            release_vec(upload.undisplaced_positions);
            release_vec(upload.undisplaced_normals);
            release_vec(upload.undisplaced_uv_tangents);
            release_vec(upload.generated);
            release_vec(upload.triangle_random_per_island);
            release_vec(upload.triangle_ptex_face_id);
            release_vec(upload.ptex_uv_corner);
            release_vec(upload.attributes);
            release_vec(upload.uv_tangent_layers);
          }
        }
        if (mutable_snapshot != nullptr && !mesh.refinement) {
          if (const auto mit = mutable_snapshot->geometries.find(id);
              mit != mutable_snapshot->geometries.end()) {
            auto &m = mit->second;
            release_vec(m.positions);
            release_vec(m.triangles);
            release_vec(m.triangle_material_slots);
            release_vec(m.triangle_smooth);
            release_vec(m.uv_layers);
            release_vec(m.color_attributes);
            release_vec(m.float_attributes);
            release_vec(m.float2_attributes);
            release_vec(m.float3_attributes);
            release_vec(m.volume_grids);
            if (!m.authoritative_vertex_normals) {
              release_vec(m.normals.values);
            }
          }
        }
      }
    }
  }
  result.attributes.valid = true;

  if (const char *vram_trace = std::getenv("PSYCLES_VRAM_TRACE");
      vram_trace != nullptr && std::strcmp(vram_trace, "1") == 0) {
    LUISA_INFO(
        "[VRAM] svm_geometry_stats compact_ptex_meshes={} compact_ptex_tris={} "
        "fallback_ptex_meshes={} fallback_ptex_tris={} vertex_normal_meshes={} "
        "vertex_normal_verts={} corner_normal_meshes={} corner_normal_corners={}",
        packing_stats.compact_ptex_meshes, packing_stats.compact_ptex_tris,
        packing_stats.fallback_ptex_meshes, packing_stats.fallback_ptex_tris,
        packing_stats.vertex_normal_meshes, packing_stats.vertex_normal_verts,
        packing_stats.corner_normal_meshes, packing_stats.corner_normal_corners);
  }
  const auto attr_begin = Clock::now() - attr_duration;

  // Keep ordinary attributes and every existing offset unchanged. Append
  // optional full precision scalar weights to the same paged 32-bit buffer.
  // The device reads them only for the meshes that explicitly request them.
  for (const auto &[id, mesh] : snapshot.geometries) {
    if (!mesh.authoritative_vertex_normals) { continue; }
    if (mesh.refinement || mesh.normals.domain != scene::MeshAttributeDomain::point ||
        mesh.normals.values.size() != mesh.positions.size() || mesh.normals.values.empty()) {
      return reject("Expected an authored normal vector per linear mesh vertex");
    }
    const auto &normals = mesh_uploads[resource_geometry_indices.at(id)].normals;
    const auto t = static_mesh_transforms.find(id);
    const auto *transform = t == static_mesh_transforms.end() ? nullptr : &t->second;
    auto &words = result.attributes.attributes_normal;
    const auto start = words.size();
    constexpr auto limit = std::numeric_limits<std::int32_t>::max();
    if (start >= limit || normals.size() > limit - start) {
      return reject("Vertex normal lengths exceed the supported attribute address domain");
    }
    bool needs_weights = false;
    for (const auto n : normals) {
      const auto length = normal_vector(transform, n).length;
      if (!std::isfinite(length)) { return reject("Nonfinite vertex normal length"); }
      needs_weights |= std::abs(length - 1.f) > 4.f * std::numeric_limits<float>::epsilon();
      words.emplace_back(packed_normal{std::bit_cast<std::uint32_t>(length)});
    }
    if (!needs_weights) { words.resize(start); }
    result.normal_vector_codes.emplace(id, needs_weights ? 2u + static_cast<std::uint32_t>(start) : 1u);
  }

  // Indexed virtual vertices already include their prototype's global base.
  // The evaluator splits UV seams after smoothing. Each field shares that
  // vertex index and needs no extra offset, including the two normal fetches.
  for (const auto &[id, mesh] : snapshot.geometries) {
    if (!mesh.refinement) { continue; }
    auto &table = result.attributes;
    auto &record = table.geometries.at(result.attribute_geometry_indices.at(id));
    record.position_offset = 0;
    record.normal_offset = 0;
    for (std::size_t a = record.attribute_map_offset; a < table.attribute_map.size(); a += ATTR_PRIM_TYPES) {
      auto &entry = table.attribute_map[a];
      if (entry.id == ATTR_STD_NONE) { break; }
      if (entry.element == ATTR_ELEMENT_NONE || entry.element == ATTR_ELEMENT_MESH) { continue; }
      if (entry.id == ATTR_STD_POSITION || entry.id == ATTR_STD_VERTEX_NORMAL) {
        entry.offset = 0;
      } else if (entry.id == ATTR_STD_GENERATED) {
        // A tagged nonnegative vertex plus INT_MIN selects the generated
        // field in the signed fetch offset without growing the vertex array.
        entry.element = ATTR_ELEMENT_VERTEX;
        entry.offset = std::numeric_limits<std::int32_t>::min();
      } else if (entry.id == ATTR_STD_UV || entry.id == ATTR_STD_UV_TANGENT ||
                 entry.id == ATTR_STD_UV_TANGENT_SIGN ||
                 entry.id == ATTR_STD_UV_TANGENT_UNDISPLACED ||
                 entry.id == ATTR_STD_UV_TANGENT_SIGN_UNDISPLACED) {
        entry.element = ATTR_ELEMENT_VERTEX;
        entry.offset = 0;
      } else {
        return reject("Unsupported indexed surface attribute " + std::to_string(entry.id) +
                      " on " + mesh.name);
      }
    }
  }

  const auto triangle_begin = Clock::now();
  // Resolve only referenced slots, in original primitive order. The slot
  // array (including instance overrides) is constant within one geometry.
  constexpr auto unresolved = std::numeric_limits<std::uint32_t>::max();
  static_assert(shaders::identity::shader_mask != unresolved);
  std::vector<std::uint32_t> slot_shaders;
  std::size_t saved_lookups = 0;
  const auto shader_for = [&](const std::vector<scene::MaterialId> &slots,
                              std::size_t slot, std::uint32_t &shader,
                              std::string &diagnostic) {
    if (fast && slot_shaders[slot] != unresolved) {
      shader = slot_shaders[slot];
      ++saved_lookups;
      return true;
    }
    if (!resolve_shader_index(slots[slot], material_shader_indices, compilation,
                              shader, diagnostic)) return false;
    if (fast) slot_shaders[slot] = shader;
    return true;
  };
  std::size_t triangle_extent{};
  std::vector<bool> occupied_triangles;
  for (const auto &[id, geometry] : snapshot.geometries) {
    const auto offset_iter = triangle_primitive_offsets.find(id);
    if (offset_iter == triangle_primitive_offsets.end()) {
      return reject("Cycles mesh geometry " + std::to_string(id.value) +
                    " has no primitive offset");
    }
    const auto resource = resource_geometry_indices.find(id);
    const auto tri_count =
        (resource != resource_geometry_indices.end() &&
         resource->second < mesh_uploads.size())
            ? mesh_uploads[resource->second].triangles.size()
            : geometry.triangles.size();
    const auto offset = offset_iter->second;
    if (!checked_resize(offset, tri_count, triangle_extent)) {
      return reject("Cycles triangle vertex-index extent overflows size_t");
    }
  }
  result.triangle_vertex_indices.resize(triangle_extent);
  result.triangle_shaders.resize(triangle_extent);
  occupied_triangles.resize(triangle_extent, false);
  for (const auto &[id, geometry] : snapshot.geometries) {
    const auto offset = triangle_primitive_offsets.find(id)->second;
    const auto resource = resource_geometry_indices.find(id);
    if (resource == resource_geometry_indices.end() ||
        resource->second >= mesh_uploads.size()) {
      return reject("Cycles mesh geometry " + std::to_string(id.value) +
                    " has no finalized upload while packing triangles");
    }
    const auto &upload = mesh_uploads[resource->second];
    if (!geometry.triangles.empty() &&
        upload.triangles.size() != geometry.triangles.size()) {
      return reject(
          "Cycles mesh finalized topology differs from its primitive interval");
    }
    std::vector<scene::MaterialId> shader_slots;
    std::string diagnostic;
    if (!resolve_geometry_shader_slots(lookup_users(id), geometry, shader_slots,
                                       diagnostic)) {
      return reject(std::move(diagnostic));
    }
    if (!upload.triangle_material_slots.empty() &&
        upload.triangle_material_slots.size() != upload.triangles.size()) {
      return reject(
          "Cycles finalized triangle material image has the wrong extent");
    }
    if (!upload.triangle_smooth.empty() &&
        upload.triangle_smooth.size() != upload.triangles.size()) {
      return reject("Cycles finalized triangle smooth image has the wrong "
                    "extent");
    }
    if (geometry.triangle_material_slots.size() == upload.triangles.size() &&
        !upload.triangle_material_slots.empty() &&
        !std::ranges::equal(geometry.triangle_material_slots,
                            upload.triangle_material_slots)) {
      return reject("Cycles finalized triangle material image differs from "
                    "its source geometry");
    }
    if (geometry.triangle_smooth.size() == upload.triangles.size() &&
        !upload.triangle_smooth.empty() &&
        !std::ranges::equal(geometry.triangle_smooth,
                            upload.triangle_smooth)) {
      return reject("Cycles finalized triangle smooth image differs from its "
                    "source geometry");
    }
    const auto has_corner_normals =
        (upload.attribute_domains & geometry_normal_corner) != 0u;
    if (fast) slot_shaders.assign(shader_slots.size(), unresolved);
    for (auto i = std::size_t{}; i < upload.triangles.size(); ++i) {
      const auto destination = static_cast<std::size_t>(offset) + i;
      if (occupied_triangles[destination]) {
        return reject("Cycles triangle primitive intervals overlap");
      }
      occupied_triangles[destination] = true;
      const auto &triangle = upload.triangles[i];
      if (triangle.i0 >= upload.positions.size() ||
          triangle.i1 >= upload.positions.size() ||
          triangle.i2 >= upload.positions.size()) {
        return reject(
            "Cycles mesh triangle references a vertex outside its geometry");
      }
      result.triangle_vertex_indices[destination] = {triangle.i0, triangle.i1,
                                                     triangle.i2};
      const auto source_slot = !upload.triangle_material_slots.empty()
                                   ? upload.triangle_material_slots[i]
                               : i < geometry.triangle_material_slots.size()
                                   ? geometry.triangle_material_slots[i]
                                   : 0u;
      const auto slot = std::min<std::size_t>(source_slot,
                                              shader_slots.size() - 1u);
      std::uint32_t shader{};
      if (!shader_for(shader_slots, slot, shader, diagnostic)) {
        return reject(std::move(diagnostic));
      }
      // Mesh::pack_shaders ignores authored flatness when corner normals are
      // present: the corner-normal attribute already carries that topology,
      // and every triangle is decorated smooth so the kernel interpolates it.
      const auto smooth =
          has_corner_normals ||
          (!upload.triangle_smooth.empty()
               ? upload.triangle_smooth[i] != 0u
               : i < geometry.triangle_smooth.size() &&
                     geometry.triangle_smooth[i] != 0u);
      result.triangle_shaders[destination] =
          shaders::identity::surface(shader, smooth);
    }
  }

  const auto curve_begin = Clock::now();
  std::size_t curve_extent{};
  std::vector<bool> occupied_curves;
  for (const auto &[id, geometry] : snapshot.curve_geometries) {
    const auto offset_iter = curve_primitive_offsets.find(id);
    if (offset_iter == curve_primitive_offsets.end()) {
      return reject("Cycles curve geometry " + std::to_string(id.value) +
                    " has no primitive offset");
    }
    const auto offset = offset_iter->second;
    if (!checked_resize(offset, geometry.curve_first_key.size(),
                        curve_extent)) {
      return reject("Cycles curve extent overflows size_t");
    }
  }
  result.curves.resize(curve_extent);
  occupied_curves.resize(curve_extent, false);
  for (const auto &[id, geometry] : snapshot.curve_geometries) {
    const auto offset = curve_primitive_offsets.find(id)->second;
    if (geometry.keys.size() >
        static_cast<std::size_t>(std::numeric_limits<std::uint32_t>::max())) {
      return reject("Cycles curve key table is not representable as uint32");
    }
    std::vector<scene::MaterialId> shader_slots;
    std::string diagnostic;
    if (!resolve_geometry_shader_slots(lookup_users(id), geometry, shader_slots,
                                       diagnostic)) {
      return reject(std::move(diagnostic));
    }
    if (fast) slot_shaders.assign(shader_slots.size(), unresolved);
    for (auto curve = std::size_t{}; curve < geometry.curve_first_key.size();
         ++curve) {
      const auto destination = static_cast<std::size_t>(offset) + curve;
      if (occupied_curves[destination]) {
        return reject("Cycles curve primitive intervals overlap");
      }
      occupied_curves[destination] = true;
      const auto first = geometry.curve_first_key[curve];
      const auto end = curve + 1u < geometry.curve_first_key.size()
                           ? geometry.curve_first_key[curve + 1u]
                           : static_cast<std::uint32_t>(geometry.keys.size());
      if (first > geometry.keys.size() || end > geometry.keys.size() ||
          first > static_cast<std::uint32_t>(
                      std::numeric_limits<std::int32_t>::max()) ||
          end < first ||
          end - first > static_cast<std::uint32_t>(
                            std::numeric_limits<std::int32_t>::max())) {
        return reject("Cycles curve key interval is not representable");
      }
      const auto slot = curve < geometry.curve_material_slots.size()
                            ? geometry.curve_material_slots[curve]
                            : 0u;
      const auto resolved_slot = std::min<std::size_t>(slot, shader_slots.size() - 1u);
      std::uint32_t shader{};
      if (!shader_for(shader_slots, resolved_slot, shader, diagnostic)) {
        return reject(std::move(diagnostic));
      }
      result.curves[destination] = KernelCurve{
          .shader_id = std::bit_cast<std::int32_t>(
              shaders::identity::surface(shader, false)),
          .first_key = static_cast<std::int32_t>(first),
          .num_keys = static_cast<std::int32_t>(end - first),
          .type =
              curve_primitive_type(geometry.shape)};
    }
  }
  if (const auto *trace = std::getenv("PSYCLES_VRAM_TRACE");
      fast || (trace && std::string_view{trace} == "1")) {
    const auto ms = [](Clock::duration d) {
      return std::chrono::duration<double, std::milli>(d).count();
    };
    LUISA_INFO("[SVM] fast={} input_workers={} inputs_ms={:.2f} attributes_ms={:.2f} triangles_ms={:.2f} "
               "curves_ms={:.2f} saved_shader_lookups={}",
               fast, input_workers.size(), ms(attr_begin - input_begin),
               ms(triangle_begin - attr_begin), ms(curve_begin - triangle_begin),
               ms(Clock::now() - curve_begin), saved_lookups);
  }
  result.valid = true;
  return result;
}

} // namespace psycles::render::detail
