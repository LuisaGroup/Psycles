#include "stage_access.h"
#include <psycles/io/lens_prescription.h>

#ifdef PSYCLES_HAS_OPENUSD

namespace psycles::adapter::usd::stage_detail {

[[nodiscard]] bool prepare_curve_controls(
    const pxr::UsdGeomCurves &curves, const UsdSample &sample,
    pxr::VtArray<int> &counts, pxr::VtArray<pxr::GfVec3f> &points, CurveWidths &widths,
    const basis_curves::Layout &layout, std::vector<CurveUvSource> *layers,
    CurveNormals *normals) {
    if (counts.empty() || points.empty() ||
        !widths.supported(counts.size(), points.size(), layout.varying)) {
        return false;
    }
    if (layout.basis == scene::CurveBasis::bspline_spans) {
        const pxr::UsdGeomNurbsCurves nurbs{curves.GetPrim()};
        return prepare_cubic_nurbs(nurbs, sample, counts, points, widths, layers, normals);
    }
    return true;
}

[[nodiscard]] bool has_applied_schema(
    const pxr::UsdPrim &prim,
    const pxr::TfToken &schema) {
    const auto applied = prim.GetAppliedSchemas();
    if (std::find(applied.begin(), applied.end(), schema) != applied.end()) {
        return true;
    }
    static const pxr::TfToken kApiSchemasKey("apiSchemas");
    pxr::SdfTokenListOp api_schemas_op;
    if (prim.GetMetadata(kApiSchemasKey, &api_schemas_op)) {
        std::vector<pxr::TfToken> composed;
        api_schemas_op.ApplyOperations(&composed);
        return std::find(composed.begin(), composed.end(), schema) != composed.end();
    }
    return false;
}

[[nodiscard]] scene::CameraModelDesc authored_camera_model(
    const UsdSample &sample, const pxr::UsdPrim &prim,
    scene::CameraProjection projection, float focal, float film_radius,
    std::vector<std::string> &diagnostics) {
    const auto unsupported = [&](const std::string &why) {
        diagnostics.push_back(prim.GetPath().GetString() +
                              " uses the standard camera because " + why);
        return scene::CameraModelDesc{};
    };
    const auto get = [&](const char *name, auto &v) {
        const auto attr = prim.GetAttribute(pxr::TfToken(name));
        return !attr || !attr.HasAuthoredValueOpinion() || sample.attribute(attr, &v);
    };
    const auto get_float = [&](const char *name, float &v, bool *present = nullptr) -> bool {
        const auto attr = prim.GetAttribute(pxr::TfToken(name));
        const bool has_value = attr && (attr.HasAuthoredValueOpinion() || attr.HasValue());
        if (present) { *present = has_value; }
        if (!has_value) { return true; }
        if (sample.attribute(attr, &v)) { return true; }
        double dv = 0.0;
        if (sample.attribute(attr, &dv)) {
            v = static_cast<float>(dv);
            return true;
        }
        return false;
    };
    const auto get_image_size = [&](const char *name, std::uint32_t &w, std::uint32_t &h) -> bool {
        const auto attr = prim.GetAttribute(pxr::TfToken(name));
        if (!attr || (!attr.HasAuthoredValueOpinion() && !attr.HasValue())) { return true; }
        pxr::GfVec2i sz(0, 0);
        if (!sample.attribute(attr, &sz)) { return false; }
        if (sz[0] < 0 || sz[1] < 0 || (sz[0] == 0) != (sz[1] == 0)) { return false; }
        w = static_cast<std::uint32_t>(sz[0]);
        h = static_cast<std::uint32_t>(sz[1]);
        return true;
    };

    bool classic_enabled = false;
    if (!get("al_distort_enabled", classic_enabled)) {
        return unsupported("al_distort_enabled is invalid");
    }

    static const pxr::TfToken kOpenCvPinholeApi("OmniLensDistortionOpenCvPinholeAPI");
    static const pxr::TfToken kOpenCvFisheyeApi("OmniLensDistortionOpenCvFisheyeAPI");
    const bool has_pinhole_api = has_applied_schema(prim, kOpenCvPinholeApi);
    const bool has_fisheye_api = has_applied_schema(prim, kOpenCvFisheyeApi);

    std::string omni_model;
    bool omni_model_authored = false;
    if (const auto attr = prim.GetAttribute(pxr::TfToken("omni:lensdistortion:model"));
        attr && attr.HasAuthoredValueOpinion()) {
        omni_model_authored = true;
        pxr::TfToken tok;
        if (sample.attribute(attr, &tok)) {
            omni_model = tok.GetString();
        } else if (!sample.attribute(attr, &omni_model)) {
            return unsupported("omni:lensdistortion:model is invalid");
        }
    }

    scene::CameraModelKind omni_kind = scene::CameraModelKind::standard;
    if (omni_model_authored && !omni_model.empty()) {
        if (omni_model == "opencvPinhole") {
            if (has_fisheye_api) {
                return unsupported("conflicting OpenCV lens distortion API schemas are applied");
            }
            omni_kind = scene::CameraModelKind::opencv_pinhole;
        } else if (omni_model == "opencvFisheye") {
            if (has_pinhole_api) {
                return unsupported("conflicting OpenCV lens distortion API schemas are applied");
            }
            omni_kind = scene::CameraModelKind::equidistant;
        } else {
            return unsupported("the authored lens distortion model is unsupported: " + omni_model);
        }
    } else if (has_pinhole_api && has_fisheye_api) {
        return unsupported("conflicting OpenCV lens distortion API schemas are applied");
    } else if (has_pinhole_api) {
        omni_kind = scene::CameraModelKind::opencv_pinhole;
    } else if (has_fisheye_api) {
        omni_kind = scene::CameraModelKind::equidistant;
    }

    if (classic_enabled && omni_kind != scene::CameraModelKind::standard) {
        return unsupported("multiple authored camera distortion models are enabled");
    }

    if (omni_kind == scene::CameraModelKind::opencv_pinhole) {
        if (projection != scene::CameraProjection::perspective) {
            return unsupported("OpenCV pinhole distortion requires a perspective camera");
        }
        scene::OpenCvPinholeCoefficients c{};
        if (!get_image_size("omni:lensdistortion:opencvPinhole:imageSize", c.width, c.height)) {
            return unsupported("OpenCV pinhole imageSize is invalid");
        }
        bool fx_present = false, fy_present = false;
        bool cx_present = false, cy_present = false;
        if (!get_float("omni:lensdistortion:opencvPinhole:fx", c.fx, &fx_present) ||
            !get_float("omni:lensdistortion:opencvPinhole:fy", c.fy, &fy_present) ||
            !get_float("omni:lensdistortion:opencvPinhole:cx", c.cx, &cx_present) ||
            !get_float("omni:lensdistortion:opencvPinhole:cy", c.cy, &cy_present) ||
            !fx_present || !fy_present) {
            return unsupported("OpenCV pinhole calibration data is invalid");
        }
        if (!cx_present && c.width > 0u) { c.cx = 0.5f * static_cast<float>(c.width) - 0.5f; }
        if (!cy_present && c.height > 0u) { c.cy = 0.5f * static_cast<float>(c.height) - 0.5f; }
        float s1 = 0.f, s2 = 0.f, s3 = 0.f, s4 = 0.f;
        if (!get_float("omni:lensdistortion:opencvPinhole:s1", s1) ||
            !get_float("omni:lensdistortion:opencvPinhole:s2", s2) ||
            !get_float("omni:lensdistortion:opencvPinhole:s3", s3) ||
            !get_float("omni:lensdistortion:opencvPinhole:s4", s4) ||
            !std::isfinite(s1) || !std::isfinite(s2) ||
            !std::isfinite(s3) || !std::isfinite(s4) ||
            s1 != 0.f || s2 != 0.f || s3 != 0.f || s4 != 0.f) {
            return unsupported("OpenCV thin-prism distortion coefficients (s1-s4) are unsupported");
        }
        if (!get_float("omni:lensdistortion:opencvPinhole:k1", c.distortion[0]) ||
            !get_float("omni:lensdistortion:opencvPinhole:k2", c.distortion[1]) ||
            !get_float("omni:lensdistortion:opencvPinhole:p1", c.distortion[2]) ||
            !get_float("omni:lensdistortion:opencvPinhole:p2", c.distortion[3]) ||
            !get_float("omni:lensdistortion:opencvPinhole:k3", c.distortion[4]) ||
            !get_float("omni:lensdistortion:opencvPinhole:k4", c.distortion[5]) ||
            !get_float("omni:lensdistortion:opencvPinhole:k5", c.distortion[6]) ||
            !get_float("omni:lensdistortion:opencvPinhole:k6", c.distortion[7]) ||
            !c.valid()) {
            return unsupported("OpenCV pinhole calibration data is invalid");
        }
        scene::CameraModelDesc out{};
        out.kind = scene::CameraModelKind::opencv_pinhole;
        out.opencv_pinhole = c;
        return out;
    }

    if (omni_kind == scene::CameraModelKind::equidistant) {
        if (projection != scene::CameraProjection::perspective) {
            return unsupported("OpenCV fisheye distortion requires a perspective camera");
        }
        scene::EquidistantCoefficients c{};
        if (!get_image_size("omni:lensdistortion:opencvFisheye:imageSize", c.width, c.height)) {
            return unsupported("OpenCV fisheye imageSize is invalid");
        }
        bool fx_present = false, fy_present = false;
        bool cx_present = false, cy_present = false;
        if (!get_float("omni:lensdistortion:opencvFisheye:fx", c.fx, &fx_present) ||
            !get_float("omni:lensdistortion:opencvFisheye:fy", c.fy, &fy_present) ||
            !get_float("omni:lensdistortion:opencvFisheye:cx", c.cx, &cx_present) ||
            !get_float("omni:lensdistortion:opencvFisheye:cy", c.cy, &cy_present) ||
            !fx_present || !fy_present) {
            return unsupported("OpenCV fisheye calibration data is invalid");
        }
        if (!cx_present && c.width > 0u) { c.cx = 0.5f * static_cast<float>(c.width) - 0.5f; }
        if (!cy_present && c.height > 0u) { c.cy = 0.5f * static_cast<float>(c.height) - 0.5f; }
        if (!get_float("omni:lensdistortion:opencvFisheye:k1", c.distortion[0]) ||
            !get_float("omni:lensdistortion:opencvFisheye:k2", c.distortion[1]) ||
            !get_float("omni:lensdistortion:opencvFisheye:k3", c.distortion[2]) ||
            !get_float("omni:lensdistortion:opencvFisheye:k4", c.distortion[3]) ||
            !c.valid()) {
            return unsupported("OpenCV fisheye calibration data is invalid");
        }
        scene::CameraModelDesc out{};
        out.kind = scene::CameraModelKind::equidistant;
        out.equidistant = c;
        return out;
    }

    if (!classic_enabled) return {};
    pxr::TfToken model;
    if (!get("al_distort_model", model) ||
        model != pxr::TfToken("AL_3DE_Classic_LD_Model")) {
        return unsupported("the authored distortion model is unsupported: " + model.GetString());
    }
    if (projection != scene::CameraProjection::perspective ||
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
    scene::Classic3DECoefficients c{.focal_over_radius = focal / film_radius};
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
    return {.kind = scene::CameraModelKind::classic_3de, .classic_3de = c};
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
    float gate_width, float gate_height, float focus, scene::CameraDesc &camera,
    std::vector<std::string> &diagnostics) {
    const auto file = prim.GetAttribute(pxr::TfToken("psycles:lens:file"));
    if (!file || !file.HasAuthoredValueOpinion()) { return true; }
    const auto error = [&](const std::string &reason) {
        diagnostics.emplace_back(prim.GetPath().GetString() + " compound lens: " + reason);
        return false;
    };
    if (camera.projection != scene::CameraProjection::perspective ||
        !(gate_width > 0.f && gate_height > 0.f && focus > 0.f)) {
        return error("a perspective camera, positive aperture dimensions and focusDistance are required");
    }
    if (camera.model.kind != scene::CameraModelKind::standard) {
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
        auto lens = std::make_shared<scene::CompoundLens>(io::load_lens_prescription(
            io::image_path_from_utf8(asset.GetResolvedPath()), std::hypot(width, height), distance, diameter,
            std::span<const float>{abbe.cdata(), abbe.size()}));
        if (!lens->valid()) { return error("invalid calibrated prescription"); }
        const float focal = 1000.f * lens->effective_focal_length;
        camera.sensor = scene::CameraSensor{.lens_mm = focal, .width_mm = width, .height_mm = height};
        camera.horizontal_field_of_view = 2.f * std::atan(.5f * width / focal);
        camera.field_of_view = 2.f * std::atan(.5f * height / focal);
        camera.focal_distance = distance;
        camera.aperture_radius = lens->aperture_extent();
        camera.model.kind = scene::CameraModelKind::compound_lens;
        camera.model.compound_lens = std::move(lens);
    } catch (const std::runtime_error &e) {
        return error(e.what());
    }
    return true;
}

[[nodiscard]] std::optional<scene::CameraDesc> evaluate_usd_camera_desc(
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

    scene::CameraDesc cam;
    cam.name = prim.GetName().GetString();
    cam.transform = usd_camera_transform_to_core(space, world_usd);
    cam.projection = (proj_tok == pxr::UsdGeomTokens->orthographic)
                         ? scene::CameraProjection::orthographic
                         : scene::CameraProjection::perspective;
    cam.sensor_fit = scene::CameraSensorFit::horizontal;
    if (options.use_authored_camera_model) {
        std::vector<std::string> local_diag;
        cam.model = authored_camera_model(
            sample, prim, cam.projection, focal_mm, film_radius,
            diagnostics ? *diagnostics : local_diag);
    }
    cam.sensor = scene::CameraSensor{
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
    const scene::CameraDesc &a,
    const scene::CameraDesc &b) noexcept {
    auto model_eq = [&]() noexcept {
        if (a.sensor_plugin != b.sensor_plugin || a.lens_plugin != b.lens_plugin ||
            a.model.kind != b.model.kind) return false;
        if (a.model.kind == scene::CameraModelKind::compound_lens) {
            const auto &x = a.model.compound_lens;
            const auto &y = b.model.compound_lens;
            if (x == y) { return true; }
            if (x && y && (x->program || y->program)) {
                return x->program && y->program && *x->program == *y->program;
            }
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
        if (a.model.kind == scene::CameraModelKind::classic_3de) {
            const auto &x = a.model.classic_3de;
            const auto &y = b.model.classic_3de;
            return x.distortion == y.distortion &&
                   x.anamorphic_squeeze == y.anamorphic_squeeze &&
                   x.curvature_x == y.curvature_x &&
                   x.curvature_y == y.curvature_y &&
                   x.quartic == y.quartic &&
                   x.focal_over_radius == y.focal_over_radius;
        }
        if (a.model.kind == scene::CameraModelKind::opencv_pinhole) {
            return a.model.opencv_pinhole == b.model.opencv_pinhole;
        }
        if (a.model.kind == scene::CameraModelKind::equidistant) {
            return a.model.equidistant == b.model.equidistant;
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

[[nodiscard]] std::optional<scene::LightDesc> evaluate_usd_analytic_light(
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

    scene::LightDesc light;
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
        light.type = scene::LightType::area;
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
        light.type = scene::LightType::area;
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
        light.type = scene::LightType::cylinder;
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
        light.type = light.angular_cone ? scene::LightType::spot : scene::LightType::point;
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
        light.type = scene::LightType::distant;
        light.angle = angle_deg * kDegToRad;
    }
    return light;
}

[[nodiscard]] bool light_desc_equal(
    const scene::LightDesc &a,
    const scene::LightDesc &b) noexcept {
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

// MurmurHash3 x64 128, seed zero, on five explicit 16-byte little-endian
// blocks. No record padding, host endianness, float formatting or page order
// enters the checksum. Include the template's resolved geometry and visibility.
void hash_partition_record(ReconcileChecksum128 &digest, const scene::PartitionedInstanceRecord &r,
                           const scene::PartitionedInstanceTemplate &tpl) noexcept {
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

} // namespace psycles::adapter::usd::stage_detail

#endif // PSYCLES_HAS_OPENUSD
