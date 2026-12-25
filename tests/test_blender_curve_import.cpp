#include <psycles/bridge/blender/import/scene.h>

#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using psycles::adapter::blender::load_blender_scene_bundle;
using psycles::scene::CurveShape;
using psycles::scene::GeometryId;

void expect(bool condition, const std::string &message) {
  if (!condition) {
    throw std::runtime_error{message};
  }
}

void expect_near(float actual, float expected, const std::string &message) {
  expect(std::abs(actual - expected) <= 1.0e-6f,
         message + ": got " + std::to_string(actual) + ", expected " +
             std::to_string(expected));
}

class TemporaryDirectory {

private:
  std::filesystem::path _path;

public:
  TemporaryDirectory() {
    const auto nonce =
        std::chrono::steady_clock::now().time_since_epoch().count();
    _path = std::filesystem::temp_directory_path() /
            ("psycles-curve-import-" + std::to_string(nonce));
    std::filesystem::create_directories(_path);
  }

  ~TemporaryDirectory() {
    std::error_code error;
    std::filesystem::remove_all(_path, error);
  }

  [[nodiscard]] const std::filesystem::path &path() const noexcept {
    return _path;
  }
};

struct Section {
  std::uint64_t offset{};
  std::uint64_t bytes{};
};

template <typename T>
[[nodiscard]] Section write_values(std::ofstream &stream,
                                   const std::vector<T> &values) {
  const auto offset = static_cast<std::uint64_t>(stream.tellp());
  const auto bytes = static_cast<std::uint64_t>(values.size() * sizeof(T));
  stream.write(reinterpret_cast<const char *>(values.data()),
               static_cast<std::streamsize>(bytes));
  return {.offset = offset, .bytes = bytes};
}

void write_section(std::ofstream &stream, const Section &section) {
  stream << "{\"offset\":" << section.offset << ",\"bytes\":" << section.bytes
         << '}';
}

void test_native_curve_bundle_round_trip(bool binary) {
  TemporaryDirectory temporary;
  Section keys;
  Section first_key;
  Section material_slots;
  Section uv;
  Section color;
  Section strand;
  Section key;
  Section intercept;
  Section length;
  Section random;
  std::array<std::uint64_t, 2> offsets{};
  {
    std::ofstream geometry{temporary.path() / "geometry.bin", std::ios::binary};
    geometry.write(binary ? "PSYGEO3\0" : "PSYGEO2\0", 8);
    const std::array<std::uint32_t, 2u> version{binary ? 3u : 2u, 0u};
    geometry.write(reinterpret_cast<const char *>(version.data()),
                   static_cast<std::streamsize>(sizeof(version)));
    keys =
        write_values<float>(geometry, {0.0f, 0.0f, 0.0f, 0.1f, 0.0f, 0.0f, 1.0f,
                                       0.07f, 0.25f, 0.0f, 2.0f, 0.0f});
    first_key = write_values<std::uint32_t>(geometry, {0u});
    material_slots = write_values<std::uint32_t>(geometry, {0u});
    uv = write_values<float>(geometry, {0.25f, 0.75f});
    color = write_values<float>(geometry, {0.1f, 0.2f, 0.3f, 1.0f});
    strand = write_values<float>(geometry, {1.5f});
    key = write_values<float>(geometry, {0.125f, 0.625f, 0.875f});
    intercept = write_values<float>(geometry, {0.0f, 0.45f, 1.0f});
    length = write_values<float>(geometry, {2.0311289f});
    random = write_values<float>(geometry, {0.86031276f});
    if (binary) {
      // Two separated chunks reference the same material/particle template.
      for (auto i = 0u; i < offsets.size(); ++i) {
        offsets[i] = write_values<std::uint32_t>(
            geometry, {0u, 11u + i, i ? 0xffffffffu : 0u, i}).offset;
        static_cast<void>(write_values<float>(
            geometry, {1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0,
                       2, 3, 4.0f + static_cast<float>(i), 1,
                       -0.25f, 0.5f, 1.25f, 0.125f, 0.875f}));
        static_cast<void>(write_values<std::int32_t>(
            geometry, {42, 0, 0, 0, 0, 0, 0, 0}));
        if (i == 0u) geometry.put('\0'); // exercise unaligned chunk reads
      }
    }
  }
  {
    std::ofstream scene{temporary.path() / "scene.json"};
    scene << R"JSON({
  "schema":"psycles.blender-scene.v)JSON" << (binary ? 3 : 2) << R"JSON(",
  "images":[],
  "node_groups":[],
  "materials":[],
  "render":{"width":64,"height":32,"percentage":100,"cycles":{}},
  "camera":{
    "name":"Camera","type":"PERSP",
    "transform":[1,0,0,0,0,1,0,0,0,0,1,0,0,0,0,1],
    "clip_start":0.01,"clip_end":100.0
  },
  "geometries":[],
  "curve_geometries":[{
    "name":"Particle Hair","shape":"RIBBON","subdivisions":2,
    "key_count":3,"curve_count":1,"segment_count":2,
    "keys":)JSON";
    write_section(scene, keys);
    scene << R"JSON(,
    "curve_first_key":)JSON";
    write_section(scene, first_key);
    scene << R"JSON(,
    "curve_material_slots":)JSON";
    write_section(scene, material_slots);
    scene << R"JSON(,
    "default_uv_layer":"RootUV",
    "uv_layers":[{"name":"RootUV","values":)JSON";
    write_section(scene, uv);
    scene << R"JSON(}],
    "color_attributes":[{"name":"RootColor","values":)JSON";
    write_section(scene, color);
    scene << R"JSON(}],
      "generic_attributes":[
        {"name":"Mottle","type":"FLOAT","domain":"CURVE","values":)JSON";
    write_section(scene, strand);
    scene << R"JSON(},
        {"name":"Dye","type":"FLOAT","domain":"POINT","values":)JSON";
    write_section(scene, key);
    scene << R"JSON(}],
    "intercept":)JSON";
    write_section(scene, intercept);
    scene << R"JSON(,
    "length":)JSON";
    write_section(scene, length);
    scene << R"JSON(,
    "random":)JSON";
    write_section(scene, random);
    scene << R"JSON(,
    "material_slots":[null],
    "cycles_sync":{"curve_offset":7,"segment_offset":19}
  }],
  "instances":)JSON";
    if (binary) {
      scene << R"JSON({"count":2,"record_bytes":132,"chunks":[{"offset":)JSON"
            << offsets[0] << R"JSON(,"count":1},{"offset":)JSON"
            << offsets[1] << R"JSON(,"count":1}],"templates":)JSON";
    }
    scene << R"JSON([{
    "name":"Particle Hair","geometry_type":"CURVE","geometry":0,
    "is_instance":true,
    "transform":[1,0,0,0,0,1,0,0,0,0,1,0,2,3,4,1],
    "random_id":0,"particle_index":0,
    "object_color":[0.2,0.4,0.6],"object_alpha":0.8,
    "object_pass_id":17,
    "dupli_generated":[-0.25,0.5,1.25],
    "dupli_uv":[0.125,0.875],
    "shadow_terminator_shading_offset":0.3,
    "shadow_terminator_geometry_offset":0.7,
    "cycles_particle_source":{
      "system":4,"source_index":7,"age":1.25,"lifetime":9.5,
      "location":[1,2,3],"rotation":[0.1,0.2,0.3,0.4],"size":0.75,
      "velocity":[4,5,6],"angular_velocity":[7,8,9]
    },
    "cycles_sync":{"object_index":11,"light_group":-1}
  }])JSON" << (binary ? "}" : "") << R"JSON(,
  "lights":[],"world":null,"world_environment":null
})JSON";
  }

  const auto imported = load_blender_scene_bundle(temporary.path());
  expect(imported.ok(), "native curve bundle did not import");
  expect(imported.scene->geometries.empty(), "curve became a triangle mesh");
  expect(imported.scene->curve_geometries.size() == 1u,
         "native curve geometry is missing");
  const auto &curves = imported.scene->curve_geometries.at(GeometryId{1u});
  expect(curves.shape == CurveShape::ribbon, "curve shape mismatch");
  expect(curves.subdivisions == 2u, "curve subdivisions mismatch");
  expect(curves.keys.size() == 3u, "curve key count mismatch");
  expect(curves.curve_first_key == std::vector<std::uint32_t>{0u},
         "curve first-key table mismatch");
  expect(curves.curve_material_slots == std::vector<std::uint32_t>{0u},
         "curve material table mismatch");
  expect(curves.material_slots.size() == 1u,
         "default curve material was not resolved");
  expect(curves.default_uv_layer == "RootUV",
         "default curve UV layer mismatch");
  expect(curves.uv_layers.at("RootUV").size() == 1u,
         "curve UV domain mismatch");
  expect_near(curves.uv_layers.at("RootUV")[0u].x, 0.25f,
              "curve root U");
  expect_near(curves.uv_layers.at("RootUV")[0u].y, 0.75f,
              "curve root V");
  expect(curves.color_attributes.at("RootColor").size() == 1u,
         "curve color domain mismatch");
  expect_near(curves.color_attributes.at("RootColor")[0u].x, 0.1f,
              "curve root color R");
  expect_near(curves.color_attributes.at("RootColor")[0u].w, 1.0f,
              "curve root color alpha");
  using Domain = psycles::scene::CurveFloatAttribute::Domain;
  const auto &mottle = curves.float_attributes.at("Mottle");
  const auto &dye = curves.float_attributes.at("Dye");
  expect(mottle.domain == Domain::curve &&
             mottle.values == std::vector<float>{1.5f},
         "curve scalar mismatch");
  expect(dye.domain == Domain::key &&
             dye.values == std::vector<float>{0.125f, 0.625f, 0.875f},
         "control-point scalars mismatch");
  expect_near(curves.keys[1u].w, 0.07f, "middle key radius");
  expect_near(curves.intercept[1u], 0.45f, "middle Intercept");
  expect_near(curves.length[0u], 2.0311289f, "curve Length");
  expect_near(curves.random[0u], 0.86031276f, "curve Random");
  expect(::psycles::scene::cycles_curve_offset_of(curves) == 7u &&
             ::psycles::scene::cycles_segment_offset_of(curves) == 19u,
         "Cycles curve primitive offsets mismatch");
  expect(imported.scene->instances.size() == (binary ? 2u : 1u), "curve instance is missing");
  const auto manifest = temporary.path() / "scene.json";
  std::ifstream input{manifest};
  const std::string original{std::istreambuf_iterator<char>{input}, {}};
  input.close();
  auto reject = [&](const std::string &field, const std::string &value) {
    auto malformed = original;
    malformed.replace(malformed.find(field), field.size(), value);
    std::ofstream{manifest} << malformed;
    expect(!load_blender_scene_bundle(temporary.path()).ok(),
           "malformed scalar attribute was accepted: " + value);
  };
  reject(R"("POINT")", R"("CURVE")");
  reject(R"("POINT")", R"("CORNER")");
  reject(R"("Dye")", R"("Mottle")");
  std::ofstream{manifest} << original;
  if (binary) {
    const auto &second = imported.scene->instances.rbegin()->second;
    expect(second.transform.elements[14] == 5.0f && second.random == 1.0f &&
           second.particle_index == 1u && second.cycles_compat->object_index == 12u &&
           second.cycles_compat->random_id == 0xffffffffu, "placement identity mismatch");
    const auto path = temporary.path() / "geometry.bin";
    std::filesystem::resize_file(path, std::filesystem::file_size(path) - 1u);
    expect(!load_blender_scene_bundle(temporary.path()).ok(),
           "truncated placement stream was accepted");
  }
  const auto &instance = imported.scene->instances.begin()->second;
  expect(instance.geometry == GeometryId{1u},
         "curve-local geometry index was not resolved");
  expect(::psycles::scene::cycles_object_index_of(instance) == 11u, "hair object identity mismatch");
  expect(::psycles::scene::is_blender_instance_of(instance),
         "dependency-graph instance representation was dropped");
  expect(instance.object_color == psycles::Vec3f{0.2f, 0.4f, 0.6f} &&
             std::abs(instance.object_alpha - 0.8f) <= 1.0e-6f &&
             instance.object_pass_id == 17,
         "curve KernelObject info fields did not round-trip");
  expect(instance.dupli_generated ==
                 psycles::Vec3f{-0.25f, 0.5f, 1.25f} &&
             instance.dupli_uv == psycles::Vec2f{0.125f, 0.875f},
         "curve dupli coordinates did not round-trip");
  expect_near(instance.shadow_terminator_shading_offset, 0.3f,
              "curve shading terminator source offset");
  expect_near(instance.shadow_terminator_geometry_offset, 0.7f,
              "curve geometry terminator source offset");
  const auto &particle = ::psycles::scene::cycles_particle_source_of(instance);
  expect(particle && particle->system == 4u &&
             particle->source_index == 7u &&
             particle->location == psycles::Vec3f{1.0f, 2.0f, 3.0f} &&
             particle->rotation ==
                 psycles::Vec4f{0.1f, 0.2f, 0.3f, 0.4f} &&
             particle->velocity ==
                 psycles::Vec3f{4.0f, 5.0f, 6.0f} &&
             particle->angular_velocity ==
                 psycles::Vec3f{7.0f, 8.0f, 9.0f},
         "curve raw Cycles particle source did not round-trip");
  expect_near(particle->age, 1.25f, "curve particle age");
  expect_near(particle->lifetime, 9.5f, "curve particle lifetime");
  expect_near(particle->size, 0.75f, "curve particle size");
}

} // namespace

int main() {
  try {
    test_native_curve_bundle_round_trip(false);
    test_native_curve_bundle_round_trip(true);
  } catch (const std::exception &exception) {
    std::cerr << "test failure: " << exception.what() << '\n';
    return 1;
  }
  return 0;
}
