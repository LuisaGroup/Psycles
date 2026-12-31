#include <psycles/bridge/usd/import/scene_loader.h>

#include "basis_curves.h"
#include "camera_optics.h"

#include <psycles/compiler/graph/direct_builder.h>
#include <psycles/bridge/usd/graph/builder.h>
#include <psycles/io/image.h>

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstring>
#include <fstream>
#include <limits>
#include <map>
#include <set>
#include <span>
#include <sstream>
#include <utility>

namespace psycles::adapter::usd {
namespace {

using namespace psycles::scene;
using namespace psycles::compiler;

constexpr float k_deg_to_rad = 3.14159265358979323846f / 180.0f;

[[nodiscard]] std::string to_lower(std::string_view s) {
    std::string out{s};
    for (char &ch : out) {
        ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
    }
    return out;
}

[[nodiscard]] bool probe_basic_image_dims(
    const std::vector<std::uint8_t> &bytes,
    std::string_view ext_hint,
    std::uint32_t &w,
    std::uint32_t &h) {
#if defined(PSYCLES_WITH_OPENIMAGEIO)
    psycles::io::ProbedImageInfo info{};
    if (psycles::io::probe_image_info(bytes, ext_hint, info) &&
        info.width > 0u && info.height > 0u) {
        w = info.width;
        h = info.height;
        return true;
    }
#endif
    // Minimal header fallback for PNG and PPM so encoded images pass SceneDatabase validation.
    if (bytes.size() >= 24u &&
        bytes[0] == 0x89u && bytes[1] == 'P' && bytes[2] == 'N' &&
        bytes[3] == 'G' && bytes[12] == 'I' && bytes[13] == 'H' &&
        bytes[14] == 'D' && bytes[15] == 'R') {
        w = (static_cast<std::uint32_t>(bytes[16]) << 24u) |
            (static_cast<std::uint32_t>(bytes[17]) << 16u) |
            (static_cast<std::uint32_t>(bytes[18]) << 8u) |
            static_cast<std::uint32_t>(bytes[19]);
        h = (static_cast<std::uint32_t>(bytes[20]) << 24u) |
            (static_cast<std::uint32_t>(bytes[21]) << 16u) |
            (static_cast<std::uint32_t>(bytes[22]) << 8u) |
            static_cast<std::uint32_t>(bytes[23]);
        return w > 0u && h > 0u;
    }
    if (bytes.size() >= 7u && bytes[0] == 'P' &&
        (bytes[1] == '6' || bytes[1] == '3' || bytes[1] == 'f' || bytes[1] == 'F')) {
        std::string hdr{
            reinterpret_cast<const char *>(bytes.data()),
            std::min<std::size_t>(bytes.size(), 128u)};
        std::istringstream ss{hdr};
        std::string magic;
        ss >> magic;
        while (ss.good() && ss.peek() == '#') {
            std::string dummy;
            std::getline(ss, dummy);
        }
        std::uint32_t pw = 0u, ph = 0u;
        if ((ss >> pw >> ph) && pw > 0u && ph > 0u) {
            w = pw;
            h = ph;
            return true;
        }
    }
    (void)ext_hint;
    return false;
}

[[nodiscard]] std::optional<float> prop_float(
    const UsdaPrim &prim,
    std::string_view name) noexcept {
    const auto *p = prim.find_property(name);
    if (p == nullptr || !p->scalar) return std::nullopt;
    if (const auto *d = std::get_if<double>(&*p->scalar)) {
        return static_cast<float>(*d);
    }
    if (const auto *i = std::get_if<std::int64_t>(&*p->scalar)) {
        return static_cast<float>(*i);
    }
    return std::nullopt;
}

[[nodiscard]] std::optional<bool> prop_bool(
    const UsdaPrim &prim,
    std::string_view name) noexcept {
    const auto *p = prim.find_property(name);
    if (p == nullptr || !p->scalar) return std::nullopt;
    if (const auto *b = std::get_if<bool>(&*p->scalar)) return *b;
    if (const auto *i = std::get_if<std::int64_t>(&*p->scalar)) return *i != 0;
    return std::nullopt;
}

[[nodiscard]] std::optional<Vec2f> prop_vec2(
    const UsdaPrim &prim,
    std::string_view name) noexcept {
    const auto *p = prim.find_property(name);
    if (p == nullptr || !p->scalar) return std::nullopt;
    if (const auto *v = std::get_if<Vec2f>(&*p->scalar)) return *v;
    return std::nullopt;
}

[[nodiscard]] std::optional<Vec3f> prop_vec3(
    const UsdaPrim &prim,
    std::string_view name) noexcept {
    const auto *p = prim.find_property(name);
    if (p == nullptr || !p->scalar) return std::nullopt;
    if (const auto *v = std::get_if<Vec3f>(&*p->scalar)) return *v;
    return std::nullopt;
}

[[nodiscard]] std::optional<std::string> prop_string(
    const UsdaPrim &prim,
    std::string_view name) {
    const auto *p = prim.find_property(name);
    if (p == nullptr || !p->scalar) return std::nullopt;
    if (const auto *s = std::get_if<std::string>(&*p->scalar)) return *s;
    if (const auto *a = std::get_if<UsdaAssetPath>(&*p->scalar)) return a->path;
    return std::nullopt;
}

[[nodiscard]] bool has_usda_api_schema(
    const UsdaPrim &prim,
    std::string_view schema) noexcept {
    return std::find(prim.api_schemas.begin(), prim.api_schemas.end(), schema) !=
           prim.api_schemas.end();
}

[[nodiscard]] CameraModelDesc authored_usda_camera_model(
    const UsdaPrim &prim,
    CameraProjection projection,
    std::vector<std::string> &diagnostics) {
    const auto unsupported = [&](const std::string &why) {
        diagnostics.push_back(prim.path + " uses the standard camera because " + why);
        return CameraModelDesc{};
    };
    const auto read_float = [&](std::string_view name, float &v, bool *present = nullptr) -> bool {
        const auto *p = prim.find_property(name);
        if (p == nullptr) {
            if (present) { *present = false; }
            return true;
        }
        if (present) { *present = true; }
        const auto f = prop_float(prim, name);
        if (!f) { return false; }
        v = *f;
        return true;
    };
    const auto read_image_size = [&](std::string_view name, std::uint32_t &w, std::uint32_t &h) -> bool {
        const auto *p = prim.find_property(name);
        if (p == nullptr) { return true; }
        const auto v = prop_vec2(prim, name);
        if (!v || !std::isfinite(v->x) || !std::isfinite(v->y) ||
            v->x < 0.0f || v->y < 0.0f ||
            std::floor(v->x) != v->x || std::floor(v->y) != v->y ||
            static_cast<double>(v->x) > static_cast<double>(std::numeric_limits<std::uint32_t>::max()) ||
            static_cast<double>(v->y) > static_cast<double>(std::numeric_limits<std::uint32_t>::max())) {
            return false;
        }
        const auto iw = static_cast<std::uint32_t>(v->x);
        const auto ih = static_cast<std::uint32_t>(v->y);
        if ((iw == 0u) != (ih == 0u)) { return false; }
        w = iw;
        h = ih;
        return true;
    };

    bool classic_enabled = false;
    if (const auto *p = prim.find_property("al_distort_enabled"); p != nullptr) {
        const auto b = prop_bool(prim, "al_distort_enabled");
        if (!b) { return unsupported("al_distort_enabled is invalid"); }
        classic_enabled = *b;
    }

    const bool has_pinhole_api =
        has_usda_api_schema(prim, "OmniLensDistortionOpenCvPinholeAPI");
    const bool has_fisheye_api =
        has_usda_api_schema(prim, "OmniLensDistortionOpenCvFisheyeAPI");

    std::string omni_model;
    bool omni_model_authored = false;
    if (const auto *p = prim.find_property("omni:lensdistortion:model"); p != nullptr) {
        omni_model_authored = true;
        const auto s = prop_string(prim, "omni:lensdistortion:model");
        if (!s) { return unsupported("omni:lensdistortion:model is invalid"); }
        omni_model = *s;
    }

    CameraModelKind omni_kind = CameraModelKind::standard;
    if (omni_model_authored && !omni_model.empty()) {
        if (omni_model == "opencvPinhole") {
            if (has_fisheye_api) {
                return unsupported("conflicting OpenCV lens distortion API schemas are applied");
            }
            omni_kind = CameraModelKind::opencv_pinhole;
        } else if (omni_model == "opencvFisheye") {
            if (has_pinhole_api) {
                return unsupported("conflicting OpenCV lens distortion API schemas are applied");
            }
            omni_kind = CameraModelKind::equidistant;
        } else {
            return unsupported("the authored lens distortion model is unsupported: " + omni_model);
        }
    } else if (has_pinhole_api && has_fisheye_api) {
        return unsupported("conflicting OpenCV lens distortion API schemas are applied");
    } else if (has_pinhole_api) {
        omni_kind = CameraModelKind::opencv_pinhole;
    } else if (has_fisheye_api) {
        omni_kind = CameraModelKind::equidistant;
    }

    if (classic_enabled && omni_kind != CameraModelKind::standard) {
        return unsupported("multiple authored camera distortion models are enabled");
    }

    if (omni_kind == CameraModelKind::opencv_pinhole) {
        if (projection != CameraProjection::perspective) {
            return unsupported("OpenCV pinhole distortion requires a perspective camera");
        }
        OpenCvPinholeCoefficients c{};
        if (!read_image_size("omni:lensdistortion:opencvPinhole:imageSize", c.width, c.height)) {
            return unsupported("OpenCV pinhole imageSize is invalid");
        }
        bool fx_present = false, fy_present = false;
        bool cx_present = false, cy_present = false;
        if (!read_float("omni:lensdistortion:opencvPinhole:fx", c.fx, &fx_present) ||
            !read_float("omni:lensdistortion:opencvPinhole:fy", c.fy, &fy_present) ||
            !read_float("omni:lensdistortion:opencvPinhole:cx", c.cx, &cx_present) ||
            !read_float("omni:lensdistortion:opencvPinhole:cy", c.cy, &cy_present) ||
            !fx_present || !fy_present) {
            return unsupported("OpenCV pinhole calibration data is invalid");
        }
        if (!cx_present && c.width > 0u) { c.cx = 0.5f * static_cast<float>(c.width) - 0.5f; }
        if (!cy_present && c.height > 0u) { c.cy = 0.5f * static_cast<float>(c.height) - 0.5f; }
        float s1 = 0.f, s2 = 0.f, s3 = 0.f, s4 = 0.f;
        if (!read_float("omni:lensdistortion:opencvPinhole:s1", s1) ||
            !read_float("omni:lensdistortion:opencvPinhole:s2", s2) ||
            !read_float("omni:lensdistortion:opencvPinhole:s3", s3) ||
            !read_float("omni:lensdistortion:opencvPinhole:s4", s4) ||
            !std::isfinite(s1) || !std::isfinite(s2) ||
            !std::isfinite(s3) || !std::isfinite(s4) ||
            s1 != 0.f || s2 != 0.f || s3 != 0.f || s4 != 0.f) {
            return unsupported("OpenCV thin-prism distortion coefficients (s1-s4) are unsupported");
        }
        if (!read_float("omni:lensdistortion:opencvPinhole:k1", c.distortion[0]) ||
            !read_float("omni:lensdistortion:opencvPinhole:k2", c.distortion[1]) ||
            !read_float("omni:lensdistortion:opencvPinhole:p1", c.distortion[2]) ||
            !read_float("omni:lensdistortion:opencvPinhole:p2", c.distortion[3]) ||
            !read_float("omni:lensdistortion:opencvPinhole:k3", c.distortion[4]) ||
            !read_float("omni:lensdistortion:opencvPinhole:k4", c.distortion[5]) ||
            !read_float("omni:lensdistortion:opencvPinhole:k5", c.distortion[6]) ||
            !read_float("omni:lensdistortion:opencvPinhole:k6", c.distortion[7]) ||
            !c.valid()) {
            return unsupported("OpenCV pinhole calibration data is invalid");
        }
        CameraModelDesc out{};
        out.kind = CameraModelKind::opencv_pinhole;
        out.opencv_pinhole = c;
        return out;
    }

    if (omni_kind == CameraModelKind::equidistant) {
        if (projection != CameraProjection::perspective) {
            return unsupported("OpenCV fisheye distortion requires a perspective camera");
        }
        EquidistantCoefficients c{};
        if (!read_image_size("omni:lensdistortion:opencvFisheye:imageSize", c.width, c.height)) {
            return unsupported("OpenCV fisheye imageSize is invalid");
        }
        bool fx_present = false, fy_present = false;
        bool cx_present = false, cy_present = false;
        if (!read_float("omni:lensdistortion:opencvFisheye:fx", c.fx, &fx_present) ||
            !read_float("omni:lensdistortion:opencvFisheye:fy", c.fy, &fy_present) ||
            !read_float("omni:lensdistortion:opencvFisheye:cx", c.cx, &cx_present) ||
            !read_float("omni:lensdistortion:opencvFisheye:cy", c.cy, &cy_present) ||
            !fx_present || !fy_present) {
            return unsupported("OpenCV fisheye calibration data is invalid");
        }
        if (!cx_present && c.width > 0u) { c.cx = 0.5f * static_cast<float>(c.width) - 0.5f; }
        if (!cy_present && c.height > 0u) { c.cy = 0.5f * static_cast<float>(c.height) - 0.5f; }
        if (!read_float("omni:lensdistortion:opencvFisheye:k1", c.distortion[0]) ||
            !read_float("omni:lensdistortion:opencvFisheye:k2", c.distortion[1]) ||
            !read_float("omni:lensdistortion:opencvFisheye:k3", c.distortion[2]) ||
            !read_float("omni:lensdistortion:opencvFisheye:k4", c.distortion[3]) ||
            !c.valid()) {
            return unsupported("OpenCV fisheye calibration data is invalid");
        }
        CameraModelDesc out{};
        out.kind = CameraModelKind::equidistant;
        out.equidistant = c;
        return out;
    }

    return {};
}

[[nodiscard]] std::optional<std::string> prop_meta_string(
    const UsdaProperty &prop,
    std::string_view key) {
    if (const auto it = prop.metadata.find(key); it != prop.metadata.end()) {
        if (const auto *s = std::get_if<std::string>(&it->second)) return *s;
    }
    return std::nullopt;
}

// Resolve the key, knot and strand domains independently. Values and optional
// indices borrow their storage from the stage for the duration of the import.
template<typename T>
struct UsdaCurveChannel {
    enum class Domain { constant, uniform, vertex, varying };
    Domain domain{Domain::constant};
    std::span<const T> values;
    std::span<const std::int64_t> indices;

    [[nodiscard]] bool read(const UsdaPrim &source, const UsdaProperty &prop,
                            std::size_t strands, std::size_t points, std::size_t varying,
                            bool single_width = false) {
        const bool primvar = prop.name.starts_with("primvars:");
        const auto mode = prop_meta_string(prop, "interpolation").value_or(
            primvar ? "constant" : "vertex");
        if (const auto it = prop.metadata.find("elementSize"); it != prop.metadata.end()) {
            const auto *size = std::get_if<std::int64_t>(&it->second);
            if (!size || *size != 1) { return false; }
        }
        if (prop.array) {
            const auto *array = std::get_if<std::vector<T>>(&*prop.array);
            if (!array) { return false; }
            values = *array;
        } else if (prop.scalar) {
            const auto *value = std::get_if<T>(&*prop.scalar);
            if (!value) { return false; }
            values = {value, 1u};
        } else {
            return false;
        }
        if (primvar) {
            if (const auto *idx = source.find_property(prop.name + ":indices")) {
                const auto *map = idx->array
                    ? std::get_if<std::vector<std::int64_t>>(&*idx->array) : nullptr;
                if (!map || map->empty()) { return false; }
                for (const auto index : *map) {
                    if (index < 0 || static_cast<std::size_t>(index) >= values.size()) { return false; }
                }
                indices = *map;
            }
        }
        const auto size = indices.empty() ? values.size() : indices.size();
        if (mode == "constant" || (single_width && mode == "vertex" && size == 1u)) {
            return size == 1u;
        }
        if (mode == "uniform") { domain = Domain::uniform; return size == strands; }
        if (mode == "varying") { domain = Domain::varying; return size == varying; }
        if (mode == "vertex") { domain = Domain::vertex; return size == points; }
        return false;
    }

    [[nodiscard]] bool at_knots() const { return domain == Domain::varying; }
    [[nodiscard]] bool per_key() const { return at_knots() || domain == Domain::vertex; }

    [[nodiscard]] T at(std::size_t strand, std::size_t key, std::size_t knot) const {
        const auto index = domain == Domain::constant ? 0u : domain == Domain::uniform ? strand :
                           domain == Domain::vertex ? key : knot;
        return values[indices.empty() ? index : static_cast<std::size_t>(indices[index])];
    }
};

[[nodiscard]] bool read_usda_curve_controls(
    const UsdaStage &stage, const UsdaPrim &prim, CurveGeometryDesc &curve,
    std::vector<std::string> &diagnostics) {
    const auto reject = [&](const std::string &message) {
        diagnostics.push_back("BasisCurves '" + prim.path + "' " + message);
        return false;
    };
    const auto *pts = prim.find_property("points");
    const auto *cnt = prim.find_property("curveVertexCounts");
    const auto *points = pts && pts->array ? std::get_if<std::vector<Vec3f>>(&*pts->array) : nullptr;
    const auto *counts = cnt && cnt->array
        ? std::get_if<std::vector<std::int64_t>>(&*cnt->array) : nullptr;
    if (!points || !counts) { return reject("missing points or counts"); }
    const auto layout = basis_curves::layout(
        prop_string(prim, "type").value_or("cubic"),
        prop_string(prim, "basis").value_or("bezier"),
        prop_string(prim, "wrap").value_or("nonperiodic"), *counts, points->size());
    if (!layout) { return reject("invalid or unsupported curve basis, wrap or topology"); }
    curve.basis = layout->basis;

    // Only constant primvars can be inherited. Look up the indices at the
    // same prim that supplied the value, including on an ancestor.
    std::map<std::string_view, const UsdaPrim *> sources;
    for (const auto *p = &prim; p;) {
        for (const auto &[name, prop] : p->properties) {
            if (!name.starts_with("primvars:") || name.ends_with(":indices")) { continue; }
            if (p != &prim && prop_meta_string(prop, "interpolation").value_or("constant") !=
                                  "constant") { continue; }
            sources.try_emplace(name, p);
        }
        const auto slash = p->path.rfind('/');
        if (!slash || slash == std::string::npos) { break; }
        p = stage.find_prim(std::string_view{p->path}.substr(0u, slash));
    }
    const auto read = [&](auto &out, std::string_view name, bool width) {
        const auto it = sources.find("primvars:" + std::string{name});
        const auto *owner = it == sources.end() ? &prim : it->second;
        const auto *prop = owner->find_property(it == sources.end() ? name : it->first);
        return !prop || out.read(*owner, *prop, counts->size(), points->size(), layout->varying, width);
    };
    UsdaCurveChannel<double> widths;
    UsdaCurveChannel<Vec3f> normals;
    if (!read(widths, "widths", true)) { return reject("invalid or unsupported curve widths"); }
    if (!read(normals, "normals", false)) { return reject("invalid or unsupported curve normals"); }
    std::map<std::string, UsdaCurveChannel<Vec2f>> uvs;
    for (const auto &[path, owner] : sources) {
        const auto &prop = *owner->find_property(path);
        if (prop.type_name != "float2" && prop.type_name != "float2[]" &&
            prop.type_name != "texCoord2f" && prop.type_name != "texCoord2f[]") { continue; }
        auto &uv = uvs[std::string{path.substr(9u)}];
        if (!uv.read(*owner, prop, counts->size(), points->size(), layout->varying)) {
            return reject("invalid or unsupported " + prop.name);
        }
    }
    for (const auto name : {"st", "uv", "UVMap"}) {
        if (uvs.contains(name)) { curve.default_uv_layer = name; break; }
    }
    std::size_t first{}, first_knot{};
    bool oriented{};
    const auto min_pts = layout->minimum_points();
    for (std::size_t strand = 0; strand < counts->size(); ++strand) {
        const auto n = static_cast<std::size_t>((*counts)[strand]);
        if (n >= min_pts) {
            if (layout->key_count(n) >
                std::numeric_limits<std::uint32_t>::max() - curve.keys.size()) {
                return reject("curve geometry exceeds uint32 key indexing");
            }
            curve.curve_first_key.push_back(static_cast<std::uint32_t>(curve.keys.size()));
            curve.curve_material_slots.push_back(0u);
            layout->visit_keys(n, [&](std::size_t key, std::size_t varying) {
                const auto point = first + key;
                const auto knot = first_knot + varying;
                const auto p = (*points)[point];
                const auto width = widths.values.empty() ? 1.f
                    : static_cast<float>(widths.at(strand, point, knot));
                curve.keys.push_back({p.x, p.y, p.z, width * 0.5f});
                if (!normals.values.empty()) {
                    const auto normal = normals.at(strand, point, knot);
                    oriented |= normal.x != 0.f || normal.y != 0.f || normal.z != 0.f;
                    curve.orientation_normals.push_back(normal);
                }
            });
            if (!layout->finish_strand(curve)) {
                return reject("non-finite pinned curve endpoint");
            }
            for (const auto &[name, uv] : uvs) {
                if (!uv.per_key()) {
                    curve.uv_layers[name].push_back(uv.at(strand, 0u, 0u));
                    continue;
                }
                auto &layer = curve.key_uv_layers[name];
                if (!uv.at_knots()) { layer.interpolation = CurveKeyUvLayer::Interpolation::basis; }
                layout->visit_keys(n, [&](std::size_t key, std::size_t varying) {
                    const auto knot = first_knot + varying;
                    layer.values.push_back(uv.at(strand, first + key, knot));
                });
            }
        }
        first += n;
        first_knot += layout->varying_count(n);
    }
    if (curve.curve_first_key.empty()) { return reject("no valid strands"); }
    if (!oriented) { curve.orientation_normals.clear(); }
    curve.shape = basis_curves::shape(curve.basis, oriented);
    curve.linear_radii = widths.at_knots() && curve.basis != CurveBasis::linear;
    curve.linear_normals = oriented && normals.at_knots() && curve.basis != CurveBasis::linear;
    return true;
}

[[nodiscard]] Mat4f eval_local_xform(const UsdaPrim &prim) noexcept {
    auto apply_op = [&](Mat4f &acc, std::string_view op_name) {
        const auto *prop = prim.find_property(op_name);
        if (prop == nullptr || !prop->scalar) return;
        const auto &val = *prop->scalar;
        Mat4f op{};
        if (op_name.starts_with("xformOp:translate")) {
            if (const auto *v = std::get_if<Vec3f>(&val)) {
                op = make_translation_mat4(*v);
            }
        } else if (op_name.starts_with("xformOp:scale")) {
            if (const auto *v = std::get_if<Vec3f>(&val)) {
                op = make_scale_mat4(*v);
            }
        } else if (op_name.starts_with("xformOp:rotateX") &&
                   !op_name.starts_with("xformOp:rotateXYZ") &&
                   !op_name.starts_with("xformOp:rotateXZY")) {
            if (const auto *d = std::get_if<double>(&val)) {
                op = make_rotation_x_mat4(static_cast<float>(*d) * k_deg_to_rad);
            }
        } else if (op_name.starts_with("xformOp:rotateY") &&
                   !op_name.starts_with("xformOp:rotateYXZ") &&
                   !op_name.starts_with("xformOp:rotateYZX")) {
            if (const auto *d = std::get_if<double>(&val)) {
                op = make_rotation_y_mat4(static_cast<float>(*d) * k_deg_to_rad);
            }
        } else if (op_name.starts_with("xformOp:rotateZ") &&
                   !op_name.starts_with("xformOp:rotateZYX") &&
                   !op_name.starts_with("xformOp:rotateZXY")) {
            if (const auto *d = std::get_if<double>(&val)) {
                op = make_rotation_z_mat4(static_cast<float>(*d) * k_deg_to_rad);
            }
        } else if (op_name.starts_with("xformOp:rotateXYZ")) {
            if (const auto *v = std::get_if<Vec3f>(&val)) {
                op = make_rotation_xyz_deg_mat4(*v);
            }
        } else if (op_name.starts_with("xformOp:orient")) {
            if (const auto *q = std::get_if<UsdaQuat>(&val)) {
                op = make_quat_mat4(q->real, q->i, q->j, q->k);
            } else if (const auto *v = std::get_if<Vec4f>(&val)) {
                op = make_quat_mat4(v->x, v->y, v->z, v->w);
            }
        } else if (op_name.starts_with("xformOp:transform")) {
            if (const auto *m = std::get_if<Mat4f>(&val)) {
                op = *m;
            }
        }
        acc = multiply_mat4(acc, op);
    };

    Mat4f local{};
    const auto *order = prim.find_property("xformOpOrder");
    if (order != nullptr && order->array) {
        if (const auto *ops = std::get_if<std::vector<std::string>>(&*order->array)) {
            for (const auto &op : *ops) {
                apply_op(local, op);
            }
            return local;
        }
    }
    for (const char *op : {"xformOp:transform",
                           "xformOp:translate",
                           "xformOp:orient",
                           "xformOp:rotateXYZ",
                           "xformOp:rotateZ",
                           "xformOp:rotateY",
                           "xformOp:rotateX",
                           "xformOp:scale"}) {
        apply_op(local, op);
    }
    return local;
}

[[nodiscard]] std::optional<graph::Value> convert_usda_scalar(
    const UsdaScalarValue &v) {
    return std::visit(
        [](const auto &val) -> std::optional<graph::Value> {
            using T = std::decay_t<decltype(val)>;
            if constexpr (std::is_same_v<T, bool> ||
                          std::is_same_v<T, std::int64_t> ||
                          std::is_same_v<T, double> ||
                          std::is_same_v<T, std::string> ||
                          std::is_same_v<T, Vec2f> ||
                          std::is_same_v<T, Vec3f>) {
                return graph::Value{val};
            } else if constexpr (std::is_same_v<T, UsdaAssetPath>) {
                return graph::Value{graph::Asset{val.path}};
            } else {
                return std::nullopt;
            }
        },
        v);
}

[[nodiscard]] std::optional<graph::Connection> parse_connection_target(
    std::string_view target) {
    const auto dot = target.rfind('.');
    if (dot == std::string_view::npos) {
        return std::nullopt;
    }
    std::string_view node_path = target.substr(0u, dot);
    std::string_view out_name = target.substr(dot + 1u);
    if (out_name.starts_with("outputs:")) {
        out_name.remove_prefix(8u);
    }
    return graph::Connection{
        .node = std::string{node_path},
        .output = std::string{out_name}};
}

void collect_shader_nodes_recursive(
    const UsdaPrim &prim,
    graph::Network &network) {
    if (prim.type_name == "Shader") {
        std::string sid;
        if (const auto s = prop_string(prim, "info:id")) {
            sid = *s;
        }
        auto &node = network.add_node(prim.path, sid);
        for (const auto &[pname, prop] : prim.properties) {
            if (!pname.starts_with("inputs:")) {
                continue;
            }
            const std::string in_name = pname.substr(7u);
            graph::Input &in = node.inputs[in_name];
            if (!prop.targets.empty()) {
                in.connection = parse_connection_target(prop.targets.front());
            }
            if (prop.scalar) {
                in.value = convert_usda_scalar(*prop.scalar);
            }
        }
    }
    for (const auto &child : prim.children) {
        collect_shader_nodes_recursive(child, network);
    }
}

}// namespace

std::optional<InstanceId> UsdSceneSession::find_instance(
    std::string_view prim_path) const noexcept {
    if (const auto it = _instance_ids.find(prim_path); it != _instance_ids.end()) {
        return it->second;
    }
    return std::nullopt;
}

std::optional<LightId> UsdSceneSession::find_light(
    std::string_view prim_path) const noexcept {
    if (const auto it = _light_ids.find(prim_path); it != _light_ids.end()) {
        return it->second;
    }
    return std::nullopt;
}

std::optional<CameraId> UsdSceneSession::find_camera(
    std::string_view prim_path) const noexcept {
    if (const auto it = _camera_ids.find(prim_path); it != _camera_ids.end()) {
        return it->second;
    }
    return std::nullopt;
}

std::optional<MaterialId> UsdSceneSession::find_material(
    std::string_view prim_path) const noexcept {
    if (const auto it = _material_ids.find(prim_path); it != _material_ids.end()) {
        return it->second;
    }
    return std::nullopt;
}

UsdLoadResult UsdSceneSession::load_usda_stage(
    const UsdaStage &stage,
    const std::filesystem::path &asset_base_dir,
    bool use_authored_camera_model) {
    UsdLoadResult out{.ok = false, .space = stage.space, .diagnostics = {}};
    std::vector<std::string> camera_warnings;
    _database = SceneDatabase{};
    _space = stage.space;
    _timing = {};
    _next_id = 1u;
    _retained_openusd.reset();
    _material_ids.clear();
    _image_ids.clear();
    _geometry_ids.clear();
    _instance_ids.clear();
    _light_ids.clear();
    _camera_ids.clear();

    SceneDelta delta{.base_revision = _database.snapshot().revision};
    std::map<std::pair<std::string, ImageColorSpace>, ImageId> loaded_images;

    auto resolve_image_asset = [&](
        std::string_view asset_path,
        ImageColorSpace cs) -> std::optional<ImageId> {
        if (asset_path.empty()) return std::nullopt;
        std::filesystem::path resolved{asset_path};
        if (resolved.is_relative() && !asset_base_dir.empty()) {
            resolved = (asset_base_dir / resolved).lexically_normal();
        }
        const std::string key_str = resolved.generic_string();
        if (const auto it = loaded_images.find({key_str, cs});
            it != loaded_images.end()) {
            return it->second;
        }
        std::ifstream f{resolved, std::ios::binary};
        if (!f) {
            out.diagnostics.push_back(
                "Missing USD image asset: " + resolved.string());
            return std::nullopt;
        }
        std::vector<std::uint8_t> bytes{
            std::istreambuf_iterator<char>(f),
            std::istreambuf_iterator<char>()};
        std::uint32_t w = 0u, h = 0u;
        const std::string ext = to_lower(resolved.extension().string());
        if (!probe_basic_image_dims(bytes, ext, w, h)) {
            out.diagnostics.push_back(
                "Failed to probe dimensions of USD image: " + resolved.string());
            return std::nullopt;
        }
        const ImageId id{_next_id++};
        ImageDesc desc;
        desc.name = resolved.filename().string();
        desc.source_format = ext.empty() ? "unknown" : ext.substr(1u);
        desc.color_space = cs;
        desc.width = w;
        desc.height = h;
        desc.encoded_data = std::move(bytes);
        delta.emplace<UpsertImage>(id, std::move(desc));
        loaded_images.emplace(std::make_pair(key_str, cs), id);
        _image_ids.emplace(key_str, id);
        return id;
    };

    // Fallback default material
    const DirectMaterialBuilder dmb;
    const MaterialId default_mat_id{_next_id++};
    delta.emplace<UpsertMaterial>(
        default_mat_id,
        dmb.build_pbr({.name = "__usd_default_pbr",
                       .base_color = {0.75f, 0.75f, 0.75f},
                       .roughness = 0.5f}));

    const graph::MaterialBuilder material_builder;
    std::set<std::string, std::less<>> prototype_prim_paths;

    // Pass 1: Collect Material prims and PointInstancer prototype roots.
    auto collect_materials_and_protos = [&](auto &&self, const UsdaPrim &prim) -> void {
        if (prim.type_name == "Material") {
            graph::Network net;
            net.material_name = prim.name;
            // Match the OpenUSD importer's preference for connected RenderMan outputs.
            const auto output = [&](std::string_view ri, std::string_view universal)
                -> std::optional<graph::Connection> {
                const auto *prop = prim.find_property(ri);
                if (!prop || prop->targets.empty()) prop = prim.find_property(universal);
                if (!prop || prop->targets.empty()) return std::nullopt;
                return parse_connection_target(prop->targets.front());
            };
            net.surface_output = output("outputs:ri:surface", "outputs:surface");
            net.volume_output = output("outputs:ri:volume", "outputs:volume");
            collect_shader_nodes_recursive(prim, net);
            auto lowered = material_builder.build(net, resolve_image_asset);
            if (!lowered.ok()) {
                for (const auto &d : lowered.diagnostics) {
                    out.diagnostics.push_back(
                        "Material '" + prim.path + "': " + d.message);
                }
            } else {
                const MaterialId mid{_next_id++};
                delta.emplace<UpsertMaterial>(mid, std::move(*lowered.material));
                _material_ids.emplace(prim.path, mid);
            }
        }
        if (prim.type_name == "PointInstancer") {
            if (const auto *rel = prim.find_property("prototypes")) {
                for (const auto &t : rel->targets) {
                    prototype_prim_paths.insert(t);
                }
            }
        }
        for (const auto &c : prim.children) {
            self(self, c);
        }
    };
    for (const auto &root : stage.root_prims) {
        collect_materials_and_protos(collect_materials_and_protos, root);
    }

    auto resolve_bound_material = [&](
        const UsdaPrim &prim,
        const std::vector<MaterialId> &inherited) -> MaterialId {
        if (const auto *rel = prim.find_property("material:binding");
            rel != nullptr && !rel->targets.empty()) {
            if (const auto mit = _material_ids.find(rel->targets.front());
                mit != _material_ids.end()) {
                return mit->second;
            }
        }
        if (!inherited.empty()) {
            return inherited.back();
        }
        return default_mat_id;
    };

    auto build_mesh_geometry = [&](
        const UsdaPrim &prim,
        MaterialId bound_mat) -> std::optional<GeometryId> {
        const auto *pts_prop = prim.find_property("points");
        const auto *cnt_prop = prim.find_property("faceVertexCounts");
        const auto *idx_prop = prim.find_property("faceVertexIndices");
        if (pts_prop == nullptr || !pts_prop->array ||
            cnt_prop == nullptr || !cnt_prop->array ||
            idx_prop == nullptr || !idx_prop->array) {
            out.diagnostics.push_back("Mesh '" + prim.path + "' missing topology");
            return std::nullopt;
        }
        const auto *pts = std::get_if<std::vector<Vec3f>>(&*pts_prop->array);
        const auto *counts =
            std::get_if<std::vector<std::int64_t>>(&*cnt_prop->array);
        const auto *indices =
            std::get_if<std::vector<std::int64_t>>(&*idx_prop->array);
        if (pts == nullptr || counts == nullptr || indices == nullptr) {
            out.diagnostics.push_back("Mesh '" + prim.path + "' invalid topology types");
            return std::nullopt;
        }

        const bool left_handed =
            prop_string(prim, "orientation").value_or("rightHanded") == "leftHanded";

        TriangleMeshDesc mesh;
        mesh.name = prim.name;
        mesh.positions = *pts;
        mesh.material_slots.push_back(bound_mat);

        // GeomSubset material slots
        std::map<std::int64_t, std::uint32_t> face_slot_overrides;
        for (const auto &child : prim.children) {
            if (child.type_name != "GeomSubset") continue;
            const auto *fidx_prop = child.find_property("indices");
            const auto *mrel = child.find_property("material:binding");
            if (fidx_prop == nullptr || !fidx_prop->array ||
                mrel == nullptr || mrel->targets.empty()) {
                continue;
            }
            const auto mit = _material_ids.find(mrel->targets.front());
            if (mit == _material_ids.end()) continue;
            const auto slot_idx = static_cast<std::uint32_t>(mesh.material_slots.size());
            mesh.material_slots.push_back(mit->second);
            if (const auto *fidx =
                    std::get_if<std::vector<std::int64_t>>(&*fidx_prop->array)) {
                for (const auto f : *fidx) {
                    face_slot_overrides[f] = slot_idx;
                }
            }
        }
        const bool has_subsets = !face_slot_overrides.empty();

        // Check normals & primvars:st
        const auto *nrm_prop = prim.find_property("normals");
        const std::vector<Vec3f> *src_normals = nullptr;
        std::string nrm_interp = "faceVarying";
        if (nrm_prop != nullptr && nrm_prop->array) {
            src_normals = std::get_if<std::vector<Vec3f>>(&*nrm_prop->array);
            nrm_interp = prop_meta_string(*nrm_prop, "interpolation")
                             .value_or("faceVarying");
        }
        const bool use_point_normals =
            src_normals != nullptr &&
            (nrm_interp == "vertex" || nrm_interp == "varying") &&
            src_normals->size() == pts->size();
        const bool use_corner_normals =
            src_normals != nullptr && !use_point_normals &&
            src_normals->size() == indices->size();
        if (use_point_normals) {
            mesh.normals.domain = MeshAttributeDomain::point;
            mesh.normals.values = *src_normals;
        } else if (use_corner_normals) {
            mesh.normals.domain = MeshAttributeDomain::corner;
        }

        const UsdaProperty *st_prop = prim.find_property("primvars:st");
        std::string st_name = "st";
        if (st_prop == nullptr) {
            st_prop = prim.find_property("primvars:uv");
            st_name = "uv";
        }
        const std::vector<Vec2f> *src_uvs = nullptr;
        const std::vector<std::int64_t> *st_indices = nullptr;
        std::string st_interp = "faceVarying";
        if (st_prop != nullptr && st_prop->array) {
            src_uvs = std::get_if<std::vector<Vec2f>>(&*st_prop->array);
            st_interp = prop_meta_string(*st_prop, "interpolation")
                            .value_or("faceVarying");
            if (const auto *ip = prim.find_property("primvars:" + st_name + ":indices");
                ip != nullptr && ip->array) {
                st_indices =
                    std::get_if<std::vector<std::int64_t>>(&*ip->array);
            }
        }
        const bool use_point_uvs =
            src_uvs != nullptr && st_indices == nullptr &&
            (st_interp == "vertex" || st_interp == "varying") &&
            src_uvs->size() == pts->size();
        const bool use_corner_uvs =
            src_uvs != nullptr && !use_point_uvs &&
            ((st_indices != nullptr && st_indices->size() == indices->size()) ||
             src_uvs->size() == indices->size());
        if (use_point_uvs) {
            mesh.uv.domain = MeshAttributeDomain::point;
            mesh.uv.values = *src_uvs;
            mesh.uv_layers[st_name] = mesh.uv;
        } else if (use_corner_uvs) {
            mesh.uv.domain = MeshAttributeDomain::corner;
        }

        std::size_t corner_cursor = 0u;
        for (std::size_t f = 0u; f < counts->size(); ++f) {
            const auto vc = static_cast<std::size_t>(
                std::max<std::int64_t>((*counts)[f], 0));
            if (corner_cursor + vc > indices->size()) {
                out.diagnostics.push_back(
                    "Mesh '" + prim.path + "' faceVertexIndices out of bounds");
                return std::nullopt;
            }
            const auto face_slot_it =
                face_slot_overrides.find(static_cast<std::int64_t>(f));
            const std::uint32_t face_slot =
                (face_slot_it != face_slot_overrides.end()) ? face_slot_it->second
                                                            : 0u;
            for (std::size_t t = 1u; t + 1u < vc; ++t) {
                std::size_t c0 = corner_cursor;
                std::size_t c1 = corner_cursor + t;
                std::size_t c2 = corner_cursor + t + 1u;
                if (left_handed) {
                    std::swap(c1, c2);
                }
                mesh.triangles.push_back({
                    static_cast<std::uint32_t>((*indices)[c0]),
                    static_cast<std::uint32_t>((*indices)[c1]),
                    static_cast<std::uint32_t>((*indices)[c2])});
                if (has_subsets) {
                    mesh.triangle_material_slots.push_back(face_slot);
                }
                if (use_corner_normals) {
                    mesh.normals.values.push_back((*src_normals)[c0]);
                    mesh.normals.values.push_back((*src_normals)[c1]);
                    mesh.normals.values.push_back((*src_normals)[c2]);
                }
                if (use_corner_uvs) {
                    auto fetch_uv = [&](std::size_t c) -> Vec2f {
                        if (st_indices != nullptr) {
                            const auto idx =
                                static_cast<std::size_t>((*st_indices)[c]);
                            return idx < src_uvs->size() ? (*src_uvs)[idx]
                                                         : Vec2f{};
                        }
                        return (*src_uvs)[c];
                    };
                    mesh.uv.values.push_back(fetch_uv(c0));
                    mesh.uv.values.push_back(fetch_uv(c1));
                    mesh.uv.values.push_back(fetch_uv(c2));
                }
            }
            corner_cursor += vc;
        }
        if (use_corner_uvs) {
            mesh.uv_layers[st_name] = mesh.uv;
        }

        const GeometryId gid{_next_id++};
        delta.emplace<UpsertGeometry>(gid, std::move(mesh));
        _geometry_ids.emplace(prim.path, gid);
        return gid;
    };

    auto build_curve_geometry = [&](
        const UsdaPrim &prim,
        MaterialId bound_mat) -> std::optional<GeometryId> {
        CurveGeometryDesc curve;
        curve.name = prim.name;
        curve.material_slots.push_back(bound_mat);
        if (!read_usda_curve_controls(stage, prim, curve, out.diagnostics)) {
            ++out.stats.unsupported_curves;
            return std::nullopt;
        }
        out.stats.emitted_curves += curve.curve_first_key.size();
        ++out.stats.emitted_curve_geometries;
        const GeometryId gid{_next_id++};
        delta.emplace<UpsertCurveGeometry>(gid, std::move(curve));
        _geometry_ids.emplace(prim.path, gid);
        return gid;
    };

    std::optional<CameraId> first_camera;
    bool has_world = false;

    auto is_under_prototype = [&](std::string_view path) -> bool {
        for (const auto &proto_path : prototype_prim_paths) {
            if (path == proto_path ||
                path.starts_with(std::string{proto_path} + "/")) {
                return true;
            }
        }
        return false;
    };

    auto traverse = [&](
        auto &&self,
        const UsdaPrim &prim,
        const Mat4f &parent_world_usd,
        std::vector<MaterialId> mat_stack,
        bool inside_instancer_scope) -> void {
        if (prim.type_name == "Material") {
            return;
        }
        const Mat4f local_usd = eval_local_xform(prim);
        const Mat4f world_usd = multiply_mat4(parent_world_usd, local_usd);

        if (const auto *rel = prim.find_property("material:binding");
            rel != nullptr && !rel->targets.empty()) {
            if (const auto mit = _material_ids.find(rel->targets.front());
                mit != _material_ids.end()) {
                mat_stack.push_back(mit->second);
            }
        }

        if (inside_instancer_scope || is_under_prototype(prim.path)) {
            return;
        }

        if (prim.type_name == "Mesh") {
            const auto bound_mat = resolve_bound_material(prim, mat_stack);
            if (const auto gid = build_mesh_geometry(prim, bound_mat)) {
                const InstanceId iid{_next_id++};
                delta.emplace<UpsertInstance>(
                    iid,
                    InstanceDesc{
                        .name = prim.name,
                        .geometry = *gid,
                        .transform = usd_transform_to_core(_space, world_usd)});
                _instance_ids.emplace(prim.path, iid);
            }
        } else if (prim.type_name == "BasisCurves") {
            const auto bound_mat = resolve_bound_material(prim, mat_stack);
            if (const auto gid = build_curve_geometry(prim, bound_mat)) {
                const InstanceId iid{_next_id++};
                delta.emplace<UpsertInstance>(
                    iid,
                    InstanceDesc{
                        .name = prim.name,
                        .geometry = *gid,
                        .transform = usd_transform_to_core(_space, world_usd)});
                _instance_ids.emplace(prim.path, iid);
            }
        } else if (prim.type_name == "PointInstancer") {
            const auto *proto_rel = prim.find_property("prototypes");
            const auto *pidx_prop = prim.find_property("protoIndices");
            const auto *pos_prop = prim.find_property("positions");
            if (proto_rel != nullptr && pidx_prop != nullptr && pidx_prop->array &&
                pos_prop != nullptr && pos_prop->array) {
                std::vector<std::optional<GeometryId>> proto_geoms;
                for (const auto &proto_path : proto_rel->targets) {
                    const auto *proto_prim = stage.find_prim(proto_path);
                    if (proto_prim == nullptr) {
                        proto_geoms.push_back(std::nullopt);
                        continue;
                    }
                    // Find direct mesh/curve prim (or first mesh/curve child under Xform prototype)
                    const UsdaPrim *geom_prim = nullptr;
                    if (proto_prim->type_name == "Mesh" ||
                        proto_prim->type_name == "BasisCurves") {
                        geom_prim = proto_prim;
                    } else {
                        for (const auto &c : proto_prim->children) {
                            if (c.type_name == "Mesh" ||
                                c.type_name == "BasisCurves") {
                                geom_prim = &c;
                                break;
                            }
                        }
                    }
                    if (geom_prim == nullptr) {
                        proto_geoms.push_back(std::nullopt);
                        continue;
                    }
                    const auto bmat = resolve_bound_material(*geom_prim, mat_stack);
                    if (geom_prim->type_name == "Mesh") {
                        proto_geoms.push_back(build_mesh_geometry(*geom_prim, bmat));
                    } else {
                        proto_geoms.push_back(build_curve_geometry(*geom_prim, bmat));
                    }
                }
                const auto *pidx =
                    std::get_if<std::vector<std::int64_t>>(&*pidx_prop->array);
                const auto *pos =
                    std::get_if<std::vector<Vec3f>>(&*pos_prop->array);
                const auto *ori_prop = prim.find_property("orientations");
                const std::vector<UsdaQuat> *orients =
                    (ori_prop != nullptr && ori_prop->array)
                        ? std::get_if<std::vector<UsdaQuat>>(&*ori_prop->array)
                        : nullptr;
                const auto *scl_prop = prim.find_property("scales");
                const std::vector<Vec3f> *scales =
                    (scl_prop != nullptr && scl_prop->array)
                        ? std::get_if<std::vector<Vec3f>>(&*scl_prop->array)
                        : nullptr;
                if (pidx != nullptr && pos != nullptr) {
                    const std::size_t n = std::min(pidx->size(), pos->size());
                    for (std::size_t k = 0u; k < n; ++k) {
                        const auto pi = static_cast<std::size_t>(
                            std::max<std::int64_t>((*pidx)[k], 0));
                        if (pi >= proto_geoms.size() || !proto_geoms[pi]) {
                            continue;
                        }
                        Mat4f pt_local = make_translation_mat4((*pos)[k]);
                        if (orients != nullptr && k < orients->size()) {
                            const auto &q = (*orients)[k];
                            pt_local = multiply_mat4(
                                pt_local, make_quat_mat4(q.real, q.i, q.j, q.k));
                        }
                        if (scales != nullptr && k < scales->size()) {
                            pt_local = multiply_mat4(
                                pt_local, make_scale_mat4((*scales)[k]));
                        }
                        const Mat4f inst_world =
                            multiply_mat4(world_usd, pt_local);
                        const InstanceId iid{_next_id++};
                        delta.emplace<UpsertInstance>(
                            iid,
                            InstanceDesc{
                                .name = prim.name + "#" + std::to_string(k),
                                .geometry = *proto_geoms[pi],
                                .transform = usd_transform_to_core(_space, inst_world)});
                        _instance_ids.emplace(
                            prim.path + "#" + std::to_string(k), iid);
                        if (k == 0u) {
                            _instance_ids.emplace(prim.path, iid);
                        }
                    }
                }
            }
            for (const auto &c : prim.children) {
                self(self, c, world_usd, mat_stack, true);
            }
            return;
        } else if (prim.type_name == "Camera") {
            CameraDesc cam;
            cam.name = prim.name;
            const std::string proj =
                prop_string(prim, "projection").value_or("perspective");
            cam.projection = (proj == "orthographic")
                                 ? CameraProjection::orthographic
                                 : CameraProjection::perspective;
            if (use_authored_camera_model) {
                cam.model = authored_usda_camera_model(
                    prim, cam.projection, camera_warnings);
            }
            cam.transform = usd_camera_transform_to_core(_space, world_usd);
            const float focal_mm = prop_float(prim, "focalLength").value_or(50.0f);
            const float haperture =
                prop_float(prim, "horizontalAperture").value_or(20.955f);
            const float vaperture =
                prop_float(prim, "verticalAperture").value_or(haperture);
            cam.sensor = CameraSensor{
                .lens_mm = focal_mm,
                .width_mm = haperture,
                .height_mm = vaperture};
            cam.horizontal_field_of_view =
                2.0f * std::atan(haperture / std::max(2.0f * focal_mm, 1.0e-5f));
            cam.field_of_view =
                2.0f * std::atan(vaperture / std::max(2.0f * focal_mm, 1.0e-5f));
            cam.orthographic_scale = detail::orthographic_width(haperture, _space);
            if (const auto clip = prop_vec2(prim, "clippingRange")) {
                cam.near_clip = std::max(clip->x, 1.0e-4f);
                cam.far_clip = std::max(clip->y, cam.near_clip + 1.0f);
            }
            const CameraId cid{_next_id++};
            delta.emplace<UpsertCamera>(cid, std::move(cam));
            _camera_ids.emplace(prim.path, cid);
            if (!first_camera) {
                first_camera = cid;
            }
        } else if (prim.type_name == "DomeLight" && !has_world) {
            const Vec3f col =
                prop_vec3(prim, "inputs:color").value_or(Vec3f{1.0f, 1.0f, 1.0f});
            const float intensity =
                prop_float(prim, "inputs:intensity").value_or(1.0f);
            const float exposure =
                prop_float(prim, "inputs:exposure").value_or(0.0f);
            const float strength = intensity * std::exp2(exposure);
            std::optional<ImageId> env_img;
            bool is_srgb = false;
            if (const auto tex = prop_string(prim, "inputs:texture:file")) {
                const auto ext = to_lower(
                    std::filesystem::path{*tex}.extension().string());
                is_srgb = (ext != ".exr" && ext != ".hdr" && ext != ".pfm");
                env_img = resolve_image_asset(
                    *tex, is_srgb ? ImageColorSpace::srgb : ImageColorSpace::data);
            }
            const MaterialId wid{_next_id++};
            delta.emplace<UpsertMaterial>(
                wid,
                dmb.build_background({
                    .name = prim.name,
                    .color = col,
                    .strength = strength,
                    .environment_image = env_img,
                    .environment_is_srgb = is_srgb}));
            delta.emplace<SetWorldShader>(wid);
            has_world = true;
        } else if (prim.type_name == "RectLight" ||
                   prim.type_name == "DiskLight" ||
                   prim.type_name == "SphereLight" ||
                   prim.type_name == "DistantLight") {
            const Vec3f col =
                prop_vec3(prim, "inputs:color").value_or(Vec3f{1.0f, 1.0f, 1.0f});
            const float intensity =
                prop_float(prim, "inputs:intensity").value_or(1.0f);
            const float exposure =
                prop_float(prim, "inputs:exposure").value_or(0.0f);
            const bool norm = prop_bool(prim, "inputs:normalize").value_or(false);
            const float power = intensity * std::exp2(exposure);
            const float usd_area_norm_scale =
                (_space.meters_per_unit > 0.0f)
                    ? (_space.meters_per_unit * _space.meters_per_unit)
                    : 1.0f;
            const auto lt = usd_light_transform_to_core(_space, world_usd);

            LightDesc light;
            light.name = prim.name;
            light.transform = lt.transform;
            light.color = col;
            light.power = power;
            light.normalize = norm;
            if (prim.type_name == "RectLight") {
                light.type = LightType::area;
                if (light.normalize) {
                    light.power *= usd_area_norm_scale;
                }
                light.size = prop_float(prim, "inputs:width").value_or(1.0f) * lt.scale.x;
                light.size_y = prop_float(prim, "inputs:height").value_or(1.0f) * lt.scale.y;
            } else if (prim.type_name == "DiskLight") {
                light.type = LightType::area;
                if (light.normalize) {
                    light.power *= usd_area_norm_scale;
                }
                light.ellipse = true;
                const float r = prop_float(prim, "inputs:radius").value_or(0.5f);
                light.size = 2.0f * r * lt.scale.x;
                light.size_y = 2.0f * r * lt.scale.y;
            } else if (prim.type_name == "SphereLight") {
                light.type = LightType::point;
                const bool as_pt =
                    prop_bool(prim, "inputs:treatAsPoint").value_or(false);
                const float r = prop_float(prim, "inputs:radius").value_or(0.5f);
                light.size = as_pt ? 0.0f : std::max(r * lt.scale.x, 0.0f);
                light.is_sphere = !as_pt && (light.size > 0.0f);
                light.normalize = as_pt || norm;
                if (light.size > 0.0f) {
                    if (light.normalize) {
                        light.power *= usd_area_norm_scale;
                    }
                } else {
                    light.power *= usd_area_norm_scale;
                }
            } else {
                light.type = LightType::distant;
                const float ang_deg =
                    prop_float(prim, "inputs:angle").value_or(0.53f);
                light.angle = ang_deg * k_deg_to_rad;
            }

            const LightId lid{_next_id++};
            delta.emplace<UpsertLight>(lid, std::move(light));
            _light_ids.emplace(prim.path, lid);
        }

        for (const auto &c : prim.children) {
            self(self, c, world_usd, mat_stack, false);
        }
    };

    for (const auto &root : stage.root_prims) {
        traverse(traverse, root, Mat4f{}, {}, false);
    }

    if (!has_world) {
        const MaterialId wid{_next_id++};
        delta.emplace<UpsertMaterial>(
            wid,
            dmb.build_background({.name = "__usd_default_world",
                                  .color = {0.03f, 0.03f, 0.03f},
                                  .strength = 1.0f}));
        delta.emplace<SetWorldShader>(wid);
    }
    if (first_camera) {
        delta.emplace<SetActiveCamera>(*first_camera);
    }

    if (!out.diagnostics.empty()) {
        return out;
    }

    const auto apply_res = _database.apply(std::move(delta));
    if (!apply_res.committed) {
        for (const auto &d : apply_res.diagnostics) {
            out.diagnostics.push_back(d.message);
        }
        return out;
    }
    // A successful text import references no external shader documents.
    // Keep the previous archive available if this replacement failed.
    _shader_archive.reset();
    out.diagnostics.insert(
        out.diagnostics.end(), camera_warnings.begin(), camera_warnings.end());
    out.ok = true;
    return out;
}

UsdLoadResult UsdSceneSession::load_usda_string(
    std::string_view usda_text,
    const std::filesystem::path &asset_base_dir,
    bool use_authored_camera_model) {
    auto parsed = parse_usda(usda_text);
    if (!parsed.ok() || !parsed.stage) {
        return {
            .ok = false,
            .space = {},
            .diagnostics = std::move(parsed.diagnostics)};
    }
    return load_usda_stage(*parsed.stage, asset_base_dir, use_authored_camera_model);
}

UsdLoadResult UsdSceneSession::load_usda_file(
    const std::filesystem::path &usda_path,
    bool use_authored_camera_model) {
    auto parsed = parse_usda_file(usda_path);
    if (!parsed.ok() || !parsed.stage) {
        return {
            .ok = false,
            .space = {},
            .diagnostics = std::move(parsed.diagnostics)};
    }
    return load_usda_stage(*parsed.stage, usda_path.parent_path(), use_authored_camera_model);
}

UsdDeltaUpdate UsdSceneSession::update_prim_transform(
    std::string_view prim_path,
    const Mat4f &usd_world_transform,
    CompiledScene *compiled) {
    UsdDeltaUpdate res;
    const auto iid = find_instance(prim_path);
    if (!iid) {
        res.diagnostics.push_back(
            "Unknown USD instance prim '" + std::string{prim_path} + "'");
        return res;
    }
    const auto &snap = _database.snapshot();
    const auto it = snap.instances.find(*iid);
    if (it == snap.instances.end()) {
        res.diagnostics.push_back("Instance missing from SceneDatabase snapshot");
        return res;
    }
    auto inst = it->second;
    inst.transform = usd_transform_to_core(_space, usd_world_transform);
    res.delta.base_revision = snap.revision;
    res.delta.emplace<UpsertInstance>(*iid, std::move(inst));
    const auto applied = _database.apply(res.delta);
    res.committed = applied.committed;
    res.changes = applied.changes;
    for (const auto &d : applied.diagnostics) {
        res.diagnostics.push_back(d.message);
    }
    if (applied.committed && compiled != nullptr) {
        res.compiled_result = compiled->apply_delta(
            _database.snapshot(), res.delta, applied.changes);
    }
    return res;
}

UsdDeltaUpdate UsdSceneSession::update_light(
    std::string_view light_path,
    Vec3f color,
    float intensity,
    float exposure,
    CompiledScene *compiled) {
    UsdDeltaUpdate res;
    const auto lid = find_light(light_path);
    if (!lid) {
        res.diagnostics.push_back(
            "Unknown USD light prim '" + std::string{light_path} + "'");
        return res;
    }
    const auto &snap = _database.snapshot();
    const auto it = snap.lights.find(*lid);
    if (it == snap.lights.end()) {
        res.diagnostics.push_back("Light missing from SceneDatabase snapshot");
        return res;
    }
    auto light = it->second;
    light.color = color;
    light.power = intensity * std::exp2(exposure);
    res.delta.base_revision = snap.revision;
    res.delta.emplace<UpsertLight>(*lid, std::move(light));
    const auto applied = _database.apply(res.delta);
    res.committed = applied.committed;
    res.changes = applied.changes;
    for (const auto &d : applied.diagnostics) {
        res.diagnostics.push_back(d.message);
    }
    if (applied.committed && compiled != nullptr) {
        res.compiled_result = compiled->apply_delta(
            _database.snapshot(), res.delta, applied.changes);
    }
    return res;
}

UsdDeltaUpdate UsdSceneSession::update_camera(
    std::string_view camera_path,
    const Mat4f &usd_world_transform,
    std::optional<float> focal_length_mm,
    CompiledScene *compiled) {
    UsdDeltaUpdate res;
    const auto cid = find_camera(camera_path);
    if (!cid) {
        res.diagnostics.push_back(
            "Unknown USD camera prim '" + std::string{camera_path} + "'");
        return res;
    }
    const auto &snap = _database.snapshot();
    const auto it = snap.cameras.find(*cid);
    if (it == snap.cameras.end()) {
        res.diagnostics.push_back("Camera missing from SceneDatabase snapshot");
        return res;
    }
    auto cam = it->second;
    cam.transform = usd_camera_transform_to_core(_space, usd_world_transform);
    if (focal_length_mm && cam.sensor) {
        cam.sensor->lens_mm = *focal_length_mm;
        cam.horizontal_field_of_view =
            2.0f * std::atan(cam.sensor->width_mm /
                             std::max(2.0f * *focal_length_mm, 1.0e-5f));
        cam.field_of_view =
            2.0f * std::atan(cam.sensor->height_mm /
                             std::max(2.0f * *focal_length_mm, 1.0e-5f));
    }
    res.delta.base_revision = snap.revision;
    res.delta.emplace<UpsertCamera>(*cid, std::move(cam));
    res.delta.emplace<SetActiveCamera>(*cid);
    const auto applied = _database.apply(res.delta);
    res.committed = applied.committed;
    res.changes = applied.changes;
    for (const auto &d : applied.diagnostics) {
        res.diagnostics.push_back(d.message);
    }
    if (applied.committed && compiled != nullptr) {
        res.compiled_result = compiled->apply_delta(
            _database.snapshot(), res.delta, applied.changes);
    }
    return res;
}

}// namespace psycles::adapter::usd
