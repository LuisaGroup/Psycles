#include <psycles/contract/scene.h>

#include <algorithm>
#include <cmath>
#include <limits>
#include <type_traits>

namespace psycles::contract {

namespace {

template<typename Id>
[[nodiscard]] bool valid_id(Id id) noexcept {
    return id.valid();
}

[[nodiscard]] std::vector<SceneDiagnostic> validate_scene(
    const SceneSnapshot &scene) {
    std::vector<SceneDiagnostic> diagnostics;
    auto diagnose = [&](SceneDiagnosticCode code, std::string message) {
        diagnostics.emplace_back(SceneDiagnostic{
            .code = code,
            .message = std::move(message)});
    };

    for (const auto &[id, _] : scene.materials) {
        if (!valid_id(id)) {
            diagnose(
                SceneDiagnosticCode::invalid_id,
                "scene contains an invalid material identifier");
        }
    }

    for (const auto &[id, image] : scene.images) {
        if (!valid_id(id)) {
            diagnose(
                SceneDiagnosticCode::invalid_id,
                "scene contains an invalid image identifier");
        }
        if (image.udim && !image.udim->empty()) {
            for (const auto &tile : image.udim->tiles) {
                if (tile.tile_id < 1001u) {
                    diagnose(
                        SceneDiagnosticCode::invalid_reference,
                        "image '" + image.name + "' has invalid UDIM tile id");
                }
                if (!tile.load_failed &&
                    (tile.width == 0u || tile.height == 0u ||
                     (tile.encoded_data.empty() && tile.source_path.empty()))) {
                    diagnose(
                        SceneDiagnosticCode::invalid_reference,
                        "image '" + image.name +
                            "' UDIM tile has no encoded pixels or dimensions");
                }
                if (tile.load_failed && !tile.encoded_data.empty()) {
                    diagnose(
                        SceneDiagnosticCode::invalid_reference,
                        "image '" + image.name +
                            "' UDIM tile has both failed-load state and pixels");
                }
            }
        } else {
            const bool has_source =
                !image.encoded_data.empty() || !image.source_path.empty();
            const bool lazy_disk_or_ptex =
                !image.source_path.empty() &&
                (image.source_format == "ptex" || image.encoded_data.empty());
            if (!image.load_failed &&
                (!has_source ||
                 (!lazy_disk_or_ptex &&
                  (image.width == 0u || image.height == 0u)))) {
                diagnose(
                    SceneDiagnosticCode::invalid_reference,
                    "image '" + image.name +
                        "' has no encoded pixels or dimensions");
            }
            if (image.load_failed && !image.encoded_data.empty()) {
                diagnose(SceneDiagnosticCode::invalid_reference,
                         "image '" + image.name + "' has both failed-load state and pixels");
            }
        }
    }

    for (const auto &[id, mesh] : scene.geometries) {
        if (!valid_id(id)) {
            diagnose(
                SceneDiagnosticCode::invalid_id,
                "scene contains an invalid geometry identifier");
        }
        if (mesh.positions.empty() || mesh.triangles.empty()) {
            diagnose(
                SceneDiagnosticCode::invalid_mesh,
                "mesh '" + mesh.name + "' has no positions or triangles");
        }
        const auto domain_size =
            [&](MeshAttributeDomain domain) noexcept {
                switch (domain) {
                    case MeshAttributeDomain::point:
                        return mesh.positions.size();
                    case MeshAttributeDomain::corner:
                        return mesh.triangles.size() * 3u;
                    case MeshAttributeDomain::face:
                        return mesh.triangles.size();
                }
                return std::size_t{0u};
            };
        const auto validate_attribute =
            [&]<typename T>(
                std::string_view name,
                const MeshAttribute<T> &attribute,
                bool required) {
                if ((!required && attribute.values.empty()) ||
                    attribute.values.size() ==
                        domain_size(attribute.domain)) {
                    return;
                }
                diagnose(
                    SceneDiagnosticCode::invalid_mesh,
                    "mesh '" + mesh.name +
                        "' has a mismatched " +
                        std::string{name} + " count");
            };
        validate_attribute("normal attribute", mesh.normals, false);
        validate_attribute("UV attribute", mesh.uv, false);
        validate_attribute(
            "UV tangent attribute", mesh.uv_tangents, false);
        validate_attribute(
            "Generated attribute", mesh.generated, false);
        for (const auto &[name, attribute] :
             mesh.color_attributes) {
            if (name.empty()) {
                diagnose(
                    SceneDiagnosticCode::invalid_mesh,
                    "mesh '" + mesh.name +
                        "' has an unnamed color attribute");
            } else {
                validate_attribute(
                    "color attribute '" + name + "'",
                    attribute,
                    true);
            }
        }
        if (const auto *bytes = cycles_byte_color_attributes_of(mesh);
            bytes != nullptr) {
            for (const auto &[name, attribute] : *bytes) {
                if (name.empty()) {
                    diagnose(
                        SceneDiagnosticCode::invalid_mesh,
                        "mesh '" + mesh.name +
                            "' has an unnamed Cycles BYTE_COLOR attribute");
                    continue;
                }
                if (attribute.domain != MeshAttributeDomain::corner) {
                    diagnose(
                        SceneDiagnosticCode::invalid_mesh,
                        "mesh '" + mesh.name + "' Cycles BYTE_COLOR attribute '" +
                            name + "' is not corner-domain");
                    continue;
                }
                validate_attribute(
                    "Cycles BYTE_COLOR attribute '" + name + "'",
                    attribute,
                    true);
            }
        }
        const auto validate_named_map =
            [&](std::string_view label, const auto &attributes) {
                for (const auto &[name, attribute] : attributes) {
                    if (name.empty()) {
                        diagnose(
                            SceneDiagnosticCode::invalid_mesh,
                            "mesh '" + mesh.name + "' has an unnamed " +
                                std::string{label});
                    } else {
                        validate_attribute(
                            std::string{label} + " '" + name + "'",
                            attribute,
                            true);
                    }
                }
            };
        validate_named_map("float attribute", mesh.float_attributes);
        validate_named_map("float2 attribute", mesh.float2_attributes);
        validate_named_map("float3 attribute", mesh.float3_attributes);
        if (mesh.default_color_attribute &&
            !mesh.color_attributes.contains(
                *mesh.default_color_attribute)) {
            const auto *bytes = cycles_byte_color_attributes_of(mesh);
            if (bytes == nullptr ||
                !bytes->contains(*mesh.default_color_attribute)) {
                diagnose(
                    SceneDiagnosticCode::invalid_mesh,
                    "mesh '" + mesh.name +
                        "' references a missing default color attribute");
            }
        }
        for (const auto &[name, attribute] :
             mesh.uv_layers) {
            if (name.empty()) {
                diagnose(
                    SceneDiagnosticCode::invalid_mesh,
                    "mesh '" + mesh.name +
                        "' has an unnamed UV layer");
            } else {
                validate_attribute(
                    "UV layer '" + name + "'",
                    attribute,
                    true);
            }
        }
        for (const auto &[name, attribute] :
             mesh.uv_tangent_layers) {
            if (name.empty()) {
                diagnose(
                    SceneDiagnosticCode::invalid_mesh,
                    "mesh '" + mesh.name +
                        "' has an unnamed UV tangent layer");
            } else {
                validate_attribute(
                    "UV tangent layer '" + name + "'",
                    attribute,
                    true);
            }
        }
        for (const auto &triangle : mesh.triangles) {
            if (std::any_of(
                    triangle.begin(), triangle.end(),
                    [&](auto index) {
                        return static_cast<std::size_t>(index) >=
                               mesh.positions.size();
                    })) {
                diagnose(
                    SceneDiagnosticCode::invalid_mesh,
                    "mesh '" + mesh.name +
                        "' contains an out-of-range triangle index");
                break;
            }
        }
        for (auto material : mesh.material_slots) {
            if (!scene.materials.contains(material)) {
                diagnose(
                    SceneDiagnosticCode::invalid_reference,
                    "mesh '" + mesh.name +
                        "' references a missing material");
            }
        }
        if (!mesh.triangle_material_slots.empty()) {
            if (mesh.triangle_material_slots.size() != mesh.triangles.size()) {
                diagnose(
                    SceneDiagnosticCode::invalid_mesh,
                    "mesh '" + mesh.name +
                        "' has a mismatched triangle material count");
            } else if (std::any_of(
                           mesh.triangle_material_slots.begin(),
                           mesh.triangle_material_slots.end(),
                           [&](auto slot) {
                               return static_cast<std::size_t>(slot) >=
                                      mesh.material_slots.size();
                           })) {
                diagnose(
                    SceneDiagnosticCode::invalid_mesh,
                    "mesh '" + mesh.name +
                        "' contains an out-of-range material slot");
            }
        }
        if (!mesh.triangle_random_per_island.empty() &&
            mesh.triangle_random_per_island.size() !=
                mesh.triangles.size()) {
            diagnose(
                SceneDiagnosticCode::invalid_mesh,
                "mesh '" + mesh.name +
                    "' has a mismatched Random Per Island count");
        }
    }

    for (const auto &[id, curves] : scene.curve_geometries) {
        if (!valid_id(id)) {
            diagnose(
                SceneDiagnosticCode::invalid_id,
                "scene contains an invalid curve geometry identifier");
        }
        if (scene.geometries.contains(id)) {
            diagnose(
                SceneDiagnosticCode::invalid_id,
                "scene reuses one geometry identifier for a mesh and curves");
        }
        if (curves.keys.empty() || curves.curve_first_key.empty()) {
            diagnose(
                SceneDiagnosticCode::invalid_mesh,
                "curve geometry '" + curves.name +
                    "' has no keys or curves");
            continue;
        }
        if (curves.subdivisions > 4u) {
            diagnose(
                SceneDiagnosticCode::invalid_mesh,
                "curve geometry '" + curves.name +
                    "' has an out-of-range Cycles subdivision level");
        }
        if (curves.curve_first_key.front() != 0u) {
            diagnose(
                SceneDiagnosticCode::invalid_mesh,
                "curve geometry '" + curves.name +
                    "' does not begin at key zero");
        }
        for (std::size_t curve = 0u;
             curve < curves.curve_first_key.size();
             ++curve) {
            const auto begin = static_cast<std::size_t>(
                curves.curve_first_key[curve]);
            const auto end =
                curve + 1u < curves.curve_first_key.size()
                    ? static_cast<std::size_t>(
                          curves.curve_first_key[curve + 1u])
                    : curves.keys.size();
            if (begin >= end || end > curves.keys.size() ||
                end - begin < (curve_uses_four_controls(curves.basis) ? 4u : 2u) ||
                (curve_uses_independent_spans(curves.basis) && (end - begin) % 4u != 0u)) {
                diagnose(
                    SceneDiagnosticCode::invalid_mesh,
                    "curve geometry '" + curves.name +
                        "' contains an invalid key range");
                break;
            }
        }
        if (std::any_of(
                curves.keys.begin(),
                curves.keys.end(),
                [](const auto &key) noexcept {
                    return !std::isfinite(key.x) ||
                           !std::isfinite(key.y) ||
                           !std::isfinite(key.z) ||
                           !std::isfinite(key.w) || key.w < 0.0f;
                })) {
            diagnose(
                SceneDiagnosticCode::invalid_mesh,
                "curve geometry '" + curves.name +
                    "' contains a non-finite key or negative radius");
        }
        if (!curves.orientation_normals.empty() &&
            (curves.shape != CurveShape::ribbon ||
             curves.orientation_normals.size() != curves.keys.size() ||
             std::any_of(curves.orientation_normals.begin(), curves.orientation_normals.end(),
                         [](const auto &n) noexcept {
                             return !std::isfinite(n.x) || !std::isfinite(n.y) || !std::isfinite(n.z);
                         }))) {
            diagnose(SceneDiagnosticCode::invalid_mesh,
                     "invalid ribbon orientation controls in curve geometry '" + curves.name + "'");
        }
        const auto curve_count = curves.curve_first_key.size();
        const auto validate_count =
            [&](std::string_view attribute,
                std::size_t actual,
                std::size_t expected) {
                if (actual == 0u || actual == expected) {
                    return;
                }
                diagnose(
                    SceneDiagnosticCode::invalid_mesh,
                    "curve geometry '" + curves.name +
                        "' has a mismatched " +
                        std::string{attribute} + " count");
            };
        validate_count(
            "material slot", curves.curve_material_slots.size(),
            curve_count);
        const auto validate_uv = [&](const auto &name, const auto &values,
                                     std::size_t count) {
            if (values.size() != count) {
                diagnose(
                    SceneDiagnosticCode::invalid_mesh,
                    "curve geometry '" + curves.name +
                        "' has a mismatched UV layer '" + name +
                        "' count");
            }
            if (std::any_of(
                    values.begin(), values.end(),
                    [](const auto &uv) noexcept {
                        return !std::isfinite(uv.x) ||
                               !std::isfinite(uv.y);
                    })) {
                diagnose(
                    SceneDiagnosticCode::invalid_mesh,
                    "curve geometry '" + curves.name +
                        "' contains a non-finite UV coordinate in layer '" +
                        name + "'");
            }
        };
        for (const auto &[name, values] : curves.uv_layers) {
            validate_uv(name, values, curve_count);
        }
        for (const auto &[name, layer] : curves.key_uv_layers) {
            if (curves.uv_layers.contains(name)) {
                diagnose(SceneDiagnosticCode::invalid_mesh,
                    "curve geometry '" + curves.name +
                        "' has a UV layer on both the curve and key domains: '" +
                        name + "'");
            }
            validate_uv(name, layer.values, curves.keys.size());
        }
        for (const auto &[name, values] : curves.color_attributes) {
            if (values.size() != curve_count) {
                diagnose(
                    SceneDiagnosticCode::invalid_mesh,
                    "curve geometry '" + curves.name +
                        "' has a mismatched color attribute '" + name +
                        "' count");
            }
            if (std::any_of(
                    values.begin(), values.end(),
                    [](const auto &color) noexcept {
                        return !std::isfinite(color.x) ||
                               !std::isfinite(color.y) ||
                               !std::isfinite(color.z) ||
                               !std::isfinite(color.w);
                    })) {
                diagnose(
                    SceneDiagnosticCode::invalid_mesh,
                    "curve geometry '" + curves.name +
                        "' contains a non-finite color attribute '" + name +
                        "'");
            }
        }
        if (curves.default_uv_layer &&
            !curves.uv_layers.contains(*curves.default_uv_layer) &&
            !curves.key_uv_layers.contains(*curves.default_uv_layer)) {
            diagnose(
                SceneDiagnosticCode::invalid_mesh,
                "curve geometry '" + curves.name +
                    "' names a missing default UV layer '" +
                    *curves.default_uv_layer + "'");
        }
        validate_count(
            "Intercept attribute", curves.intercept.size(),
            curves.keys.size());
        validate_count(
            "Length attribute", curves.length.size(), curve_count);
        validate_count(
            "Random attribute", curves.random.size(), curve_count);
        for (auto material : curves.material_slots) {
            if (!scene.materials.contains(material)) {
                diagnose(
                    SceneDiagnosticCode::invalid_reference,
                    "curve geometry '" + curves.name +
                        "' references a missing material");
            }
        }
        if (!curves.curve_material_slots.empty() &&
            std::any_of(
                curves.curve_material_slots.begin(),
                curves.curve_material_slots.end(),
                [&](auto slot) noexcept {
                    return static_cast<std::size_t>(slot) >=
                           curves.material_slots.size();
                })) {
            diagnose(
                SceneDiagnosticCode::invalid_mesh,
                "curve geometry '" + curves.name +
                    "' contains an out-of-range material slot");
        }
    }

    for (const auto &[id, instance] : scene.instances) {
        if (!valid_id(id)) {
            diagnose(
                SceneDiagnosticCode::invalid_id,
                "scene contains an invalid instance identifier");
        }
        const auto is_mesh =
            scene.geometries.contains(instance.geometry);
        const auto is_curve =
            scene.curve_geometries.contains(instance.geometry);
        if (is_mesh == is_curve) {
            diagnose(
                SceneDiagnosticCode::invalid_reference,
                "instance '" + instance.name +
                    "' must reference exactly one geometry kind");
        }
        for (auto material : instance.material_overrides) {
            if (!scene.materials.contains(material)) {
                diagnose(
                    SceneDiagnosticCode::invalid_reference,
                    "instance '" + instance.name +
                        "' references a missing material override");
            }
        }
    }

    for (const auto &[id, camera] : scene.cameras) {
        if (!valid_id(id)) {
            diagnose(
                SceneDiagnosticCode::invalid_id,
                "scene contains an invalid camera identifier");
        }
        if (camera.near_clip <= 0.0f ||
            camera.far_clip <= camera.near_clip) {
            diagnose(
                SceneDiagnosticCode::invalid_camera,
                "camera '" + camera.name + "' has an invalid clip range");
        }
    }

    if (scene.active_camera &&
        !scene.cameras.contains(*scene.active_camera)) {
        diagnose(
            SceneDiagnosticCode::invalid_reference,
            "active camera references a missing camera");
    }

    for (const auto &[id, light] : scene.lights) {
        if (!valid_id(id)) {
            diagnose(
                SceneDiagnosticCode::invalid_id,
                "scene contains an invalid light identifier");
        }
        if (light.shader && !scene.materials.contains(*light.shader)) {
            diagnose(
                SceneDiagnosticCode::invalid_reference,
                "light '" + light.name +
                    "' references a missing shader");
        }
        if (!std::isfinite(light.color.x) ||
            !std::isfinite(light.color.y) ||
            !std::isfinite(light.color.z) ||
            !std::isfinite(light.power) ||
            !std::isfinite(light.size) ||
            !std::isfinite(light.size_y) ||
            !std::isfinite(light.spread) ||
            !std::isfinite(light.spot_angle) ||
            !std::isfinite(light.spot_smooth) ||
            !std::isfinite(light.angle) ||
            light.size < 0.0f ||
            light.size_y < 0.0f ||
            light.spread < 0.0f ||
            light.spot_angle < 0.0f ||
            light.spot_smooth < 0.0f ||
            light.angle < 0.0f) {
            diagnose(
                SceneDiagnosticCode::invalid_reference,
                "light '" + light.name +
                    "' contains invalid radiometric or shape parameters");
        }
    }

    if (scene.world_shader &&
        !scene.materials.contains(*scene.world_shader)) {
        diagnose(
            SceneDiagnosticCode::invalid_reference,
            "world references a missing shader");
    }
    if (scene.environment) {
        const auto &environment = *scene.environment;
        if (environment.nishita) {
            const auto &sky = *environment.nishita;
            if (!std::isfinite(sky.sun_elevation) ||
                !std::isfinite(sky.sun_rotation) ||
                !std::isfinite(sky.angular_diameter) ||
                !std::isfinite(sky.sun_intensity) ||
                !std::isfinite(sky.altitude) ||
                !std::isfinite(sky.air_density) ||
                !std::isfinite(sky.dust_density) ||
                !std::isfinite(sky.ozone_density) ||
                !std::isfinite(sky.background_strength)) {
                diagnose(
                    SceneDiagnosticCode::invalid_reference,
                    "world Nishita environment contains non-finite parameters");
            }
        } else {
            const auto expected =
                static_cast<std::size_t>(environment.width) *
                static_cast<std::size_t>(environment.height);
            if (environment.width == 0u ||
                environment.height == 0u ||
                environment.pixels.size() != expected) {
                diagnose(
                    SceneDiagnosticCode::invalid_reference,
                    "world environment has invalid dimensions or pixel count");
            }
        }
        for (const auto &sun : environment.suns) {
            if (sun.angular_radius <= 0.0f) {
                diagnose(
                    SceneDiagnosticCode::invalid_reference,
                    "world environment contains an invalid sun cone");
            }
        }
    }

    if (scene.partitioned_instances) {
        const auto &part = *scene.partitioned_instances;
        if (!part.coarse_cell_count && part.cells.size() > 256u) {
            diagnose(
                SceneDiagnosticCode::invalid_reference,
                "partitioned instances exceed the 256-cell bitset limit");
        }
        if (part.coarse_cell_count &&
            (part.coarse_cell_count > 256u || part.coarse_cell_count > part.cells.size() ||
             !part.coarse_max_records || part.coarse_max_records > part.records.size() ||
             part.cells.size() > std::numeric_limits<std::uint32_t>::max())) {
            diagnose(SceneDiagnosticCode::invalid_reference, "invalid coarse layout for partitioned subpages");
        }
        for (const auto &tpl : part.templates) {
            if (!scene.instances.contains(tpl.template_instance_id)) {
                diagnose(
                    SceneDiagnosticCode::invalid_reference,
                    "partitioned instance template references a missing instance");
            }
            if (!scene.geometries.contains(tpl.geometry)) {
                diagnose(
                    SceneDiagnosticCode::invalid_reference,
                    "partitioned instance template references a missing geometry");
            }
        }
        std::uint64_t covered_records = 0ull;
        for (const auto &cell : part.cells) {
            if (part.coarse_cell_count && cell.record_count > part.coarse_max_records) {
                diagnose(SceneDiagnosticCode::invalid_reference, "partitioned subpage exceeds its coarse capacity");
            }
            if (!std::isfinite(cell.bounds_min.x) || !std::isfinite(cell.bounds_min.y) ||
                !std::isfinite(cell.bounds_min.z) || !std::isfinite(cell.bounds_max.x) ||
                !std::isfinite(cell.bounds_max.y) || !std::isfinite(cell.bounds_max.z) ||
                cell.bounds_min.x > cell.bounds_max.x ||
                cell.bounds_min.y > cell.bounds_max.y ||
                cell.bounds_min.z > cell.bounds_max.z) {
                diagnose(
                    SceneDiagnosticCode::invalid_reference,
                    "partitioned cell contains invalid world bounds");
            }
            if (static_cast<std::uint64_t>(cell.first_record) +
                    static_cast<std::uint64_t>(cell.record_count) >
                part.records.size()) {
                diagnose(
                    SceneDiagnosticCode::invalid_reference,
                    "partitioned cell record range exceeds record buffer");
            }
            covered_records += cell.record_count;
        }
        if (covered_records != part.records.size()) {
            diagnose(
                SceneDiagnosticCode::invalid_reference,
                "partitioned cell ranges do not cover all records");
        }
        for (const auto &rec : part.records) {
            if (rec.template_index >= part.templates.size()) {
                diagnose(
                    SceneDiagnosticCode::invalid_reference,
                    "partitioned record references out-of-range template");
                break;
            }
            for (const float v : rec.transform_3x4) {
                if (!std::isfinite(v)) {
                    diagnose(
                        SceneDiagnosticCode::invalid_reference,
                        "partitioned record contains non-finite transform");
                    break;
                }
            }
        }
    }

    return diagnostics;
}

}// namespace

SceneApplyResult SceneDatabase::apply(const SceneDelta &delta) {
    if (delta.base_revision != _snapshot.revision) {
        return {
            .committed = false,
            .revision = _snapshot.revision,
            .changes = 0u,
            .diagnostics = {{
                .code = SceneDiagnosticCode::stale_revision,
                .message = "scene delta base revision is stale"}}};
    }

    auto candidate = _snapshot;
    std::uint64_t changes{};

    for (const auto &command : delta.commands) {
        std::visit(
            [&](const auto &operation) {
                using T = std::decay_t<decltype(operation)>;
                if constexpr (std::is_same_v<T, UpsertMaterial>) {
                    candidate.materials.insert_or_assign(
                        operation.id, operation.value);
                    changes |= change_bit(SceneChange::materials);
                } else if constexpr (std::is_same_v<T, RemoveMaterial>) {
                    candidate.materials.erase(operation.id);
                    changes |= change_bit(SceneChange::materials);
                } else if constexpr (std::is_same_v<T, UpsertImage>) {
                    candidate.images.insert_or_assign(
                        operation.id, operation.value);
                    changes |= change_bit(SceneChange::images);
                } else if constexpr (std::is_same_v<T, RemoveImage>) {
                    candidate.images.erase(operation.id);
                    changes |= change_bit(SceneChange::images);
                } else if constexpr (std::is_same_v<T, UpsertGeometry>) {
                    candidate.geometries.insert_or_assign(
                        operation.id, operation.value);
                    changes |= change_bit(SceneChange::geometry);
                } else if constexpr (std::is_same_v<T, RemoveGeometry>) {
                    candidate.geometries.erase(operation.id);
                    changes |= change_bit(SceneChange::geometry);
                } else if constexpr (
                    std::is_same_v<T, UpsertCurveGeometry>) {
                    candidate.curve_geometries.insert_or_assign(
                        operation.id, operation.value);
                    changes |= change_bit(SceneChange::geometry);
                } else if constexpr (
                    std::is_same_v<T, RemoveCurveGeometry>) {
                    candidate.curve_geometries.erase(operation.id);
                    changes |= change_bit(SceneChange::geometry);
                } else if constexpr (std::is_same_v<T, UpsertInstance>) {
                    candidate.instances.insert_or_assign(
                        operation.id, operation.value);
                    changes |= change_bit(SceneChange::instances);
                } else if constexpr (std::is_same_v<T, RemoveInstance>) {
                    candidate.instances.erase(operation.id);
                    changes |= change_bit(SceneChange::instances);
                } else if constexpr (std::is_same_v<T, UpsertCamera>) {
                    candidate.cameras.insert_or_assign(
                        operation.id, operation.value);
                    changes |= change_bit(SceneChange::cameras);
                } else if constexpr (std::is_same_v<T, RemoveCamera>) {
                    candidate.cameras.erase(operation.id);
                    changes |= change_bit(SceneChange::cameras);
                } else if constexpr (std::is_same_v<T, SetActiveCamera>) {
                    candidate.active_camera = operation.id;
                    changes |= change_bit(SceneChange::cameras);
                } else if constexpr (std::is_same_v<T, UpsertLight>) {
                    candidate.lights.insert_or_assign(
                        operation.id, operation.value);
                    changes |= change_bit(SceneChange::lights);
                } else if constexpr (std::is_same_v<T, RemoveLight>) {
                    candidate.lights.erase(operation.id);
                    changes |= change_bit(SceneChange::lights);
                } else if constexpr (std::is_same_v<T, SetWorldShader>) {
                    candidate.world_shader = operation.id;
                    if (operation.lighting) {
                        const auto &settings = *operation.lighting;
                        candidate.world_visibility_mask = settings.visibility_mask;
                        candidate.world_cast_shadow = settings.cast_shadow;
                        candidate.world_diffuse = settings.diffuse;
                        candidate.world_specular = settings.specular;
                    }
                    changes |= change_bit(SceneChange::world);
                } else if constexpr (
                    std::is_same_v<T, SetEnvironment>) {
                    candidate.environment = operation.value;
                    changes |= change_bit(SceneChange::world);
                } else if constexpr (
                    std::is_same_v<T, SetPartitionedInstances>) {
                    candidate.partitioned_instances = operation.value;
                    changes |= change_bit(SceneChange::instances);
                }
            },
            command);
    }

    auto diagnostics = validate_scene(candidate);
    if (!diagnostics.empty()) {
        return {
            .committed = false,
            .revision = _snapshot.revision,
            .changes = 0u,
            .diagnostics = std::move(diagnostics)};
    }

    ++candidate.revision;
    _snapshot = std::move(candidate);
    return {
        .committed = true,
        .revision = _snapshot.revision,
        .changes = changes,
        .diagnostics = {}};
}

}// namespace psycles::contract
