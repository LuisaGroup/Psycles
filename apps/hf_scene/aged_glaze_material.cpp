#include "aged_glaze_material.h"

#include <psycles/compiler/graph/core_nodes.h>

#include <algorithm>
#include <cmath>
#include <optional>
#include <stdexcept>

namespace psycles::apps::hf {
namespace {

using namespace psycles::compiler;
using namespace psycles::scene;

void check(bool ok, const char *what) {
    if (!ok) {
        throw std::runtime_error(std::string{"AgedGlaze06 ShaderGraph build failed at "} + what);
    }
}

[[nodiscard]] OutputRef make_const_float(ShaderGraph &g, float v) {
    const auto n = g.add_node(node_type::constant_float, "ConstFloat");
    check(g.set_input(n, "Value", SocketValue::floating(v)), "const_float");
    return {n, "Value"};
}

[[nodiscard]] OutputRef make_const_color(ShaderGraph &g, Vec3f c) {
    const auto n = g.add_node(node_type::constant_color, "ConstColor");
    check(g.set_input(n, "Color", SocketValue::color(c)), "const_color");
    return {n, "Color"};
}

[[nodiscard]] OutputRef make_map_range(
    ShaderGraph &g, OutputRef value,
    float from_min, float from_max, float to_min, float to_max,
    bool clamp = true, const char *interp = "SMOOTHSTEP") {
    const auto n = g.add_node(node_type::map_range, "MapRange");
    check(g.set_property(n, "DataType", SocketValue::string("FLOAT")) &&
              g.set_property(n, "Interpolation", SocketValue::string(interp)) &&
              g.set_property(n, "Clamp", SocketValue::boolean(clamp)) &&
              g.connect(value, n, "Value") &&
              g.set_input(n, "FromMin", SocketValue::floating(from_min)) &&
              g.set_input(n, "FromMax", SocketValue::floating(from_max)) &&
              g.set_input(n, "ToMin", SocketValue::floating(to_min)) &&
              g.set_input(n, "ToMax", SocketValue::floating(to_max)),
          "map_range");
    return {n, "Result"};
}

[[nodiscard]] OutputRef make_math_binary(
    ShaderGraph &g, const char *node_t, OutputRef a, OutputRef b) {
    const auto n = g.add_node(node_t, "MathBin");
    check(g.connect(a, n, "A") && g.connect(b, n, "B"), "math_binary");
    return {n, "Value"};
}

[[nodiscard]] OutputRef make_math_scale(ShaderGraph &g, OutputRef a, float s) {
    const auto n = g.add_node(node_type::multiply_float, "ScaleFloat");
    check(g.connect(a, n, "A") && g.set_input(n, "B", SocketValue::floating(s)), "math_scale");
    return {n, "Value"};
}

[[nodiscard]] OutputRef make_math_add_const(ShaderGraph &g, OutputRef a, float b) {
    const auto n = g.add_node(node_type::add_float, "AddConst");
    check(g.connect(a, n, "A") && g.set_input(n, "B", SocketValue::floating(b)), "math_add_const");
    return {n, "Value"};
}

[[nodiscard]] OutputRef make_clamp01(ShaderGraph &g, OutputRef a) {
    return make_map_range(g, a, 0.0f, 1.0f, 0.0f, 1.0f, true, "LINEAR");
}

[[nodiscard]] OutputRef make_clamp_range(ShaderGraph &g, OutputRef a, float lo, float hi) {
    return make_map_range(g, a, lo, hi, lo, hi, true, "LINEAR");
}

[[nodiscard]] OutputRef make_mix_float(
    ShaderGraph &g, OutputRef factor, OutputRef a, OutputRef b) {
    const auto t = make_clamp01(g, factor);
    const auto diff = make_math_binary(g, node_type::subtract_float, b, a);
    return make_math_binary(g, node_type::add_float, a,
                            make_math_binary(g, node_type::multiply_float, t, diff));
}

[[nodiscard]] OutputRef make_mix_float_const_b(
    ShaderGraph &g, OutputRef factor, OutputRef a, float b) {
    return make_mix_float(g, factor, a, make_const_float(g, b));
}

[[nodiscard]] OutputRef make_mix_color_const_b(
    ShaderGraph &g, OutputRef factor, OutputRef a, Vec3f b) {
    const auto n = g.add_node(node_type::mix_color, "MixColorConstB");
    check(g.set_property(n, "BlendMode", SocketValue::string("MIX")) &&
              g.set_property(n, "ClampFactor", SocketValue::boolean(true)) &&
              g.set_property(n, "ClampResult", SocketValue::boolean(true)) &&
              g.connect(factor, n, "Factor") &&
              g.connect(a, n, "A") &&
              g.set_input(n, "B", SocketValue::color(b)),
          "mix_color_const_b");
    return {n, "Color"};
}

[[nodiscard]] OutputRef make_noise(
    ShaderGraph &g, OutputRef pos_vec, float scale, float detail,
    float roughness, float distortion = 0.0f) {
    const auto n = g.add_node(node_type::noise_texture, "Noise3D");
    check(g.set_property(n, "Dimensions", SocketValue::unsigned_integer(3u)) &&
              g.set_property(n, "Normalize", SocketValue::boolean(true)) &&
              g.set_property(n, "NoiseType", SocketValue::string("FBM")) &&
              g.connect(pos_vec, n, "Vector") &&
              g.set_input(n, "Scale", SocketValue::floating(scale)) &&
              g.set_input(n, "Detail", SocketValue::floating(detail)) &&
              g.set_input(n, "Roughness", SocketValue::floating(roughness)) &&
              g.set_input(n, "Distortion", SocketValue::floating(distortion)),
          "noise_texture");
    return {n, "Factor"};
}

[[nodiscard]] OutputRef make_voronoi(
    ShaderGraph &g, OutputRef pos_vec, float scale, const char *feature,
    float randomness = 1.0f) {
    const auto n = g.add_node(node_type::voronoi_texture, "Voronoi3D");
    check(g.set_property(n, "Dimensions", SocketValue::unsigned_integer(3u)) &&
              g.set_property(n, "Feature", SocketValue::string(feature)) &&
              g.set_property(n, "DistanceMetric", SocketValue::string("EUCLIDEAN")) &&
              g.connect(pos_vec, n, "Vector") &&
              g.set_input(n, "Scale", SocketValue::floating(scale)) &&
              g.set_input(n, "Randomness", SocketValue::floating(randomness)),
          "voronoi_texture");
    return {n, "Distance"};
}

[[nodiscard]] OutputRef make_sqrt(ShaderGraph &g, OutputRef a, const char *label) {
    const auto n = g.add_node(node_type::math, label);
    check(g.set_property(n, "Operation", SocketValue::string("SQRT")) &&
              g.set_property(n, "Clamp", SocketValue::boolean(false)) &&
              g.connect(a, n, "A"),
          label);
    return {n, "Value"};
}

[[nodiscard]] OutputRef make_divide(ShaderGraph &g, OutputRef a, OutputRef b, const char *label) {
    const auto n = g.add_node(node_type::math, label);
    check(g.set_property(n, "Operation", SocketValue::string("DIVIDE")) &&
              g.set_property(n, "Clamp", SocketValue::boolean(false)) &&
              g.connect(a, n, "A") && g.connect(b, n, "B"),
          label);
    return {n, "Value"};
}

[[nodiscard]] OutputRef make_exp_neg(ShaderGraph &g, OutputRef w, float tau, const char *label) {
    const auto neg = make_math_scale(g, w, -std::max(tau, 0.0f));
    const auto n = g.add_node(node_type::math, label);
    check(g.set_property(n, "Operation", SocketValue::string("EXPONENT")) &&
              g.set_property(n, "Clamp", SocketValue::boolean(false)) &&
              g.connect(neg, n, "A"),
          label);
    return {n, "Value"};
}

[[nodiscard]] OutputRef make_bump(
    ShaderGraph &g, OutputRef height, float strength, float distance) {
    const auto n = g.add_node(node_type::bump, "Bump06");
    check(g.connect(height, n, "Height") &&
              g.set_input(n, "Strength", SocketValue::floating(strength)) &&
              g.set_input(n, "Distance", SocketValue::floating(distance)) &&
              g.set_input(n, "FilterWidth", SocketValue::floating(0.1f)),
          "bump06");
    return {n, "Normal"};
}

// Analytical Nyquist retention factor keep(L) = 1 / (1 + (0.75 * w_px / L)^2).
// Smoothly transitions sub-pixel grain from crisp macro detail -> mean color + roughness widening.
[[nodiscard]] OutputRef make_footprint_keep(
    ShaderGraph &g, OutputRef w_px, float feature_m, float filter_scale) {
    if (filter_scale <= 1.0e-5f || feature_m <= 1.0e-6f) {
        return make_const_float(g, 1.0f);
    }
    const float inv_l = (0.75f * filter_scale) / feature_m;
    const auto r = make_math_scale(g, w_px, inv_l);
    const auto r2 = make_math_binary(g, node_type::multiply_float, r, r);
    const auto denom = make_math_add_const(g, r2, 1.0f);
    return make_divide(g, make_const_float(g, 1.0f), denom, "FootprintKeep");
}

struct SampledZoneRgba {
    OutputRef exposure;
    OutputRef grip;
    OutputRef groove;
    OutputRef leeward;
};

struct SampledHat07History {
    OutputRef runoff_center;
    OutputRef runoff_rim;
    OutputRef grip_rub;
    OutputRef crevice_deposit;
};

[[nodiscard]] OutputRef make_abs_float_06(ShaderGraph &g, OutputRef a) {
    return make_math_binary(g, node_type::maximum_float, a, make_math_scale(g, a, -1.0f));
}

[[nodiscard]] OutputRef build_geom_normal_z_06(ShaderGraph &g) {
    const auto geom = g.add_node(node_type::geometry, "GeomNode07");
    const auto n2v = g.add_node(node_type::normal_to_vector, "GeomN2V07");
    const auto dotz = g.add_node(node_type::vector_math, "GeomDotZ07");
    check(g.connect({geom, "GeometricNormal"}, n2v, "Normal") &&
              g.set_property(dotz, "Operation", SocketValue::string("DOT_PRODUCT")) &&
              g.connect({n2v, "Vector"}, dotz, "A") &&
              g.set_input(dotz, "B", SocketValue::vector({0.0f, 0.0f, 1.0f})),
          "geom_normal_z_07");
    return {dotz, "Value"};
}

[[nodiscard]] OutputRef build_crown_map_uv_07(
    ShaderGraph &g, OutputRef obj_p, const CeramicMaterialParams &c) {
    const auto du = g.add_node(node_type::vector_math, "CrownDotU07");
    const auto dv = g.add_node(node_type::vector_math, "CrownDotV07");
    check(g.set_property(du, "Operation", SocketValue::string("DOT_PRODUCT")) &&
              g.connect(obj_p, du, "A") &&
              g.set_input(du, "B", SocketValue::vector(c.crown_map_eu)) &&
              g.set_property(dv, "Operation", SocketValue::string("DOT_PRODUCT")) &&
              g.connect(obj_p, dv, "A") &&
              g.set_input(dv, "B", SocketValue::vector(c.crown_map_ev)),
          "crown_dot_uv_07");
    const float ext = std::max(c.crown_map_extent_m, 0.01f);
    const auto u_tex = make_map_range(g, {du, "Value"}, -ext, ext, 0.0f, 1.0f, false, "LINEAR");
    const auto v_tex = make_map_range(g, {dv, "Value"}, -ext, ext, 0.0f, 1.0f, false, "LINEAR");
    const auto uv = g.add_node(node_type::combine_xyz, "CrownMapUV07");
    check(g.connect(u_tex, uv, "X") &&
              g.connect(v_tex, uv, "Y") &&
              g.set_input(uv, "Z", SocketValue::floating(0.0f)),
          "crown_map_uv_07");
    return {uv, "Vector"};
}

// Exact pole-free, seam-free full-hat meridian-disk UV matching Exp 05 bit-for-bit.
[[nodiscard]] OutputRef build_hat_meridian_disk_uv_07(
    ShaderGraph &g, OutputRef sep_x, OutputRef sep_y, OutputRef sep_z, float r_max_m) {
    const auto r2 = make_math_binary(
        g, node_type::add_float,
        make_math_binary(g, node_type::multiply_float, sep_x, sep_x),
        make_math_binary(g, node_type::multiply_float, sep_z, sep_z));
    const auto r = make_sqrt(g, r2, "Hat07DiskR");
    const auto t_crown = make_map_range(g, sep_y, 0.355f, 0.405f, 0.0f, 1.0f, true, "SMOOTHSTEP");
    const auto r_floor = make_map_range(g, t_crown, 0.0f, 1.0f, 0.165f, 0.0f, true, "LINEAR");
    const auto add_r = make_math_binary(
        g, node_type::maximum_float,
        make_math_binary(g, node_type::subtract_float, r_floor, r),
        make_const_float(g, 0.0f));
    const auto add_y = make_map_range(g, sep_y, 0.375f, -0.225f, 0.0f, 0.600f, true, "LINEAR");
    const auto s_extra = make_math_binary(g, node_type::add_float, add_r, add_y);
    const auto r_safe = make_math_binary(g, node_type::maximum_float, r, make_const_float(g, 1.0e-4f));
    const auto scale = make_math_add_const(g, make_divide(g, s_extra, r_safe, "Hat07DiskRatio"), 1.0f);
    const float rm = std::max(r_max_m, 0.25f);
    const auto u_tex = make_map_range(
        g, make_math_binary(g, node_type::multiply_float, sep_x, scale), -rm, rm, 0.0f, 1.0f, false, "LINEAR");
    const auto v_tex = make_map_range(
        g, make_math_binary(g, node_type::multiply_float, sep_z, scale), -rm, rm, 0.0f, 1.0f, false, "LINEAR");
    const auto uv = g.add_node(node_type::combine_xyz, "Hat07MeridianUV");
    check(g.connect(u_tex, uv, "X") && g.connect(v_tex, uv, "Y") &&
              g.set_input(uv, "Z", SocketValue::floating(0.0f)),
          "hat07_meridian_uv");
    return {uv, "Vector"};
}

[[nodiscard]] SampledZoneRgba sample_data_rgba_07(
    ShaderGraph &g, OutputRef uv, std::uint64_t image_id, const char *label, const char *ext = "CLIP") {
    const auto img = g.add_node(node_type::image_texture, label);
    const auto sep = g.add_node(node_type::separate_color, "SepData07");
    check(g.connect(uv, img, "Vector") &&
              g.set_property(img, "Image", SocketValue::unsigned_integer(image_id)) &&
              g.set_property(img, "Interpolation", SocketValue::string("Linear")) &&
              g.set_property(img, "Extension", SocketValue::string(ext)) &&
              g.set_property(img, "Projection", SocketValue::string("FLAT")) &&
              g.set_property(img, "ProjectionBlend", SocketValue::floating(0.0f)) &&
              g.set_property(img, "ColorSpace", SocketValue::string("Non-Color")) &&
              g.set_property(img, "UnassociateAlpha", SocketValue::boolean(false)) &&
              g.set_property(sep, "Mode", SocketValue::string("RGB")) &&
              g.connect({img, "Color"}, sep, "Color"),
          label);
    return {{sep, "R"}, {sep, "G"}, {sep, "B"}, {img, "Alpha"}};
}

// Single authoritative 07 full-hat 4-zone parser (07-golden-hat.md Sec 2.2).
// Used identically by Beauty BSDF, glaze06_bsdf diag, and glaze06_zones diag!
void sample_hat_07_zones_once(
    ShaderGraph &g, OutputRef sep_x, OutputRef sep_y, OutputRef sep_z,
    const CeramicMaterialParams &craft,
    SampledZoneRgba &out_zones, SampledHat07History &out_hist) {
    if (craft.weather_env_map_image_id == 0u || craft.weather_wear_map_image_id == 0u) {
        throw std::runtime_error{
            "MAT_GOLDEN_GLAZE_07 requires weather_env_map_path and weather_wear_map_path (never falls back to coupon)"};
    }
    const auto w_uv = build_hat_meridian_disk_uv_07(g, sep_x, sep_y, sep_z, craft.weather_map_r_max_m);
    const auto env = sample_data_rgba_07(g, w_uv, craft.weather_env_map_image_id, "Hat07WeatherEnv", "CLIP");
    const auto wear = sample_data_rgba_07(g, w_uv, craft.weather_wear_map_image_id, "Hat07WeatherWear", "CLIP");

    const auto gd_attr = g.add_node(node_type::attribute, "Hat07GrooveDepth");
    check(g.set_property(gd_attr, "Attribute", SocketValue::string("hf:groove_depth")), "hat07_groove_depth");
    const float grv_ref = (craft.groove_pool_ref_m > 1.0e-5f) ? craft.groove_pool_ref_m : 0.018f;
    const auto grv_norm = make_map_range(g, {gd_attr, "Fac"}, 0.0f, grv_ref, 0.0f, 1.0f, true, "LINEAR");

    // leeward_preserve = clamp(1.0 - 1.4 * weather_env.R, 0, 1)
    const auto lee_raw = make_clamp01(
        g, make_math_binary(g, node_type::subtract_float,
                            make_const_float(g, 1.0f), make_math_scale(g, env.exposure, 1.4f)));

    out_zones = {
        .exposure = make_clamp01(g, env.exposure),
        .grip = make_clamp01(g, wear.exposure), // wear.R = grip_polish
        .groove = grv_norm,
        .leeward = lee_raw};
    out_hist = {
        .runoff_center = make_clamp01(g, env.grip),   // env.G = runoff_center
        .runoff_rim = make_clamp01(g, env.groove),    // env.B = runoff_rim
        .grip_rub = make_clamp01(g, wear.grip),       // wear.G = grip_rub_through
        .crevice_deposit = make_clamp01(g, wear.groove)}; // wear.B = crevice_deposit
}

[[nodiscard]] OutputRef build_coupon_zone_uv(
    ShaderGraph &g, OutputRef sep_x, OutputRef sep_z, const AgedGlaze06Params &p) {
    const float u0 = p.zone_u_bounds.x;
    const float u1 = std::max(p.zone_u_bounds.y, u0 + 0.01f);
    const float v0 = p.zone_v_bounds.x;
    const float v1 = std::max(p.zone_v_bounds.y, v0 + 0.01f);
    const auto u_tex = make_map_range(g, sep_x, u0, u1, 0.0f, 1.0f, true, "LINEAR");
    const auto v_tex = make_map_range(g, sep_z, v0, v1, 0.0f, 1.0f, true, "LINEAR");
    const auto uv = g.add_node(node_type::combine_xyz, "ZoneUV06");
    check(g.connect(u_tex, uv, "X") &&
              g.connect(v_tex, uv, "Y") &&
              g.set_input(uv, "Z", SocketValue::floating(0.0f)),
          "zone_uv_06");
    return {uv, "Vector"};
}

[[nodiscard]] SampledZoneRgba sample_zone_map_06(
    ShaderGraph &g, OutputRef uv, std::uint64_t image_id) {
    const auto img = g.add_node(node_type::image_texture, "ZoneMap06Tex");
    const auto sep = g.add_node(node_type::separate_color, "ZoneMap06Sep");
    check(g.connect(uv, img, "Vector") &&
              g.set_property(img, "Image", SocketValue::unsigned_integer(image_id)) &&
              g.set_property(img, "Interpolation", SocketValue::string("Linear")) &&
              g.set_property(img, "Extension", SocketValue::string("EXTEND")) &&
              g.set_property(img, "Projection", SocketValue::string("FLAT")) &&
              g.set_property(img, "ProjectionBlend", SocketValue::floating(0.0f)) &&
              g.set_property(img, "ColorSpace", SocketValue::string("Non-Color")) &&
              g.set_property(img, "UnassociateAlpha", SocketValue::boolean(false)) &&
              g.set_property(sep, "Mode", SocketValue::string("RGB")) &&
              g.connect({img, "Color"}, sep, "Color"),
          "zone_map_06");
    return {{sep, "R"}, {sep, "G"}, {sep, "B"}, {img, "Alpha"}};
}

struct AgedGlaze06Eval {
    OutputRef base_color;
    OutputRef body_rough;
    OutputRef coat_rough;
    OutputRef coat_weight;
    OutputRef body_normal;
    OutputRef coat_normal;
};

// Shared evaluator powering BOTH beauty BSDF and exact BSDF diagnostic pass (`--mode glaze06_bsdf`).
// Supports isolated 06 coupon (`MAT_AGED_GLAZE_06`) and 07 full-hat confluence (`MAT_GOLDEN_GLAZE_07`).
[[nodiscard]] AgedGlaze06Eval eval_aged_glaze_06_fields(
    ShaderGraph &g, const AgedGlaze06Params &p, const CeramicMaterialParams *craft, bool need_normals) {
    const auto obj_attr = g.add_node(node_type::attribute, "HFObjectP06");
    check(g.set_property(obj_attr, "Attribute", SocketValue::string("hf:object_p")), "obj_p_06");
    const OutputRef obj_p{obj_attr, "Vector"};

    // Pixel footprint w_px = ViewDistance * pixel_rad (meters/pixel in object space)
    OutputRef w_px = make_const_float(g, 0.0f);
    if (p.pixel_rad > 1.0e-7f && p.footprint_filter_scale > 1.0e-5f) {
        const auto cam_d = g.add_node(node_type::camera_data, "CamData06");
        w_px = make_math_scale(g, {cam_d, "View Distance"}, p.pixel_rad);
    }

    // Spatial zone mask: explicit 07 full-hat meridian sampling OR 06 coupon XZ map (never mixed!)
    const bool is_hat_07 = (p.archetype == "MAT_GOLDEN_GLAZE_07");
    std::optional<SampledZoneRgba> zone;
    std::optional<SampledHat07History> hat_hist;
    std::optional<OutputRef> obj_y_ref;
    if (is_hat_07) {
        if (!craft) {
            throw std::runtime_error{"MAT_GOLDEN_GLAZE_07 requires craft parameters"};
        }
        const auto sep_p = g.add_node(node_type::separate_xyz, "ObjPXYZ07");
        check(g.connect({obj_attr, "Color"}, sep_p, "Vector"), "sep_xyz_07");
        obj_y_ref = OutputRef{sep_p, "Y"};
        SampledZoneRgba z07{};
        SampledHat07History h07{};
        sample_hat_07_zones_once(g, {sep_p, "X"}, {sep_p, "Y"}, {sep_p, "Z"}, *craft, z07, h07);
        zone = z07;
        hat_hist = h07;
    } else {
        const bool has_zones =
            p.zone_map_image_id != 0u &&
            (p.zone_exposure_strength > 1.0e-4f || p.zone_grip_strength > 1.0e-4f ||
             p.zone_groove_strength > 1.0e-4f || p.zone_leeward_strength > 1.0e-4f);
        if (has_zones) {
            const auto sep_p = g.add_node(node_type::separate_xyz, "ObjPXYZ06");
            check(g.connect({obj_attr, "Color"}, sep_p, "Vector"), "sep_xyz_06");
            obj_y_ref = OutputRef{sep_p, "Y"};
            const auto z_uv = build_coupon_zone_uv(g, {sep_p, "X"}, {sep_p, "Z"}, p);
            zone = sample_zone_map_06(g, z_uv, p.zone_map_image_id);
        }
    }

    // 1. Broad kiln thickness & subtle clay-under-glaze carrier (matches real pottery macro flow)
    const auto flow_map = g.add_node(node_type::mapping, "GlazeFlowMap06");
    check(g.connect(obj_p, flow_map, "Vector") &&
              g.set_input(flow_map, "Scale", SocketValue::vector({1.35f, 0.72f, 1.35f})),
          "flow_map_06");
    const auto macro_n = make_noise(g, {flow_map, "Vector"}, 7.5f, 4.0f, 0.56f, 0.24f);
    const auto melt_mod = make_noise(g, obj_p, 22.0f, 3.0f, 0.55f, 0.22f);

    // Symmetric kiln depth variation around target base_color (preserves nominal delta-EV!)
    auto col = make_const_color(g, p.base_color);
    if (p.kiln_mottle_strength > 1.0e-4f) {
        const Vec3f deeper_amber{
            p.base_color.x * 0.76f,
            p.base_color.y * 0.64f,
            p.base_color.z * 0.42f};
        const Vec3f warmer_honey{
            std::min(p.base_color.x * 1.14f, 1.0f),
            std::min(p.base_color.y * 1.14f, 1.0f),
            std::min(p.base_color.z * 1.05f, 1.0f)};
        const auto deep_w = make_math_scale(
            g, make_map_range(g, macro_n, 0.48f, 0.14f, 0.0f, 1.0f),
            std::clamp(p.kiln_mottle_strength, 0.0f, 0.65f));
        const auto warm_w = make_math_scale(
            g, make_map_range(g, macro_n, 0.52f, 0.86f, 0.0f, 1.0f),
            std::clamp(p.kiln_mottle_strength * 0.65f, 0.0f, 0.50f));
        col = make_mix_color_const_b(g, deep_w, col, deeper_amber);
        col = make_mix_color_const_b(g, warm_w, col, warmer_honey);
    }

    // 2. Ordered, UNCLAMPED base roughness & coat weight (NO 0.22 ceiling!)
    const auto fine_var = make_noise(g, obj_p, 38.0f, 4.0f, 0.58f);
    const float br_lo = std::clamp(p.roughness - p.body_rough_spread, 0.04f, 0.92f);
    const float br_hi = std::clamp(p.roughness + p.body_rough_spread, br_lo + 0.01f, 0.96f);
    auto body_rough = make_map_range(g, fine_var, 0.0f, 1.0f, br_lo, br_hi, true, "LINEAR");

    const float cr_lo = std::clamp(p.coat_roughness * p.coat_rough_lo_mul, 0.02f, 0.90f);
    const float cr_hi = std::clamp(p.coat_roughness * p.coat_rough_hi_mul, cr_lo + 0.01f, 0.94f);
    auto coat_rough = make_map_range(g, macro_n, 0.0f, 1.0f, cr_lo, cr_hi, true, "LINEAR");

    auto coat_weight = make_const_float(g, std::clamp(p.coat_weight, 0.0f, 1.0f));

    // Macro pottery wobble & wheel rings (baseline ceramic body waviness)
    const auto ring_map = g.add_node(node_type::mapping, "WheelRingMap06");
    check(g.connect(obj_p, ring_map, "Vector") &&
              g.set_input(ring_map, "Scale", SocketValue::vector({1.0f, 8.0f, 1.0f})),
          "ring_map_06");
    const auto wheel_rings = make_noise(g, {ring_map, "Vector"}, 11.0f, 3.0f, 0.45f);
    const auto clay_wobble = make_noise(g, obj_p, 13.0f, 3.0f, 0.46f);

    auto h_body = make_math_binary(
        g, node_type::add_float,
        make_math_scale(g, clay_wobble, 0.52f),
        make_math_binary(g, node_type::add_float,
                         make_math_scale(g, wheel_rings, 0.24f),
                         make_math_scale(g, fine_var, 0.16f)));
    auto h_coat = make_math_binary(
        g, node_type::add_float,
        make_math_scale(g, clay_wobble, 0.72f),
        make_math_scale(g, wheel_rings, 0.18f));

    // Pre-compute 06C zone effective fields (exposure suppressed by grip; leeward preserves quiet glass)
    OutputRef z_exp = make_const_float(g, 0.0f);
    OutputRef z_grip = make_const_float(g, 0.0f);
    OutputRef z_groove = make_const_float(g, 0.0f);
    OutputRef z_leeward = make_const_float(g, 0.0f);
    if (zone) {
        z_grip = make_clamp01(g, make_math_scale(g, zone->grip, p.zone_grip_strength));
        OutputRef grv_raw = zone->groove;
        if (!is_hat_07 && obj_y_ref && p.zone_groove_y_max < 0.90f) {
            const auto grv_y_gate = make_map_range(
                g, *obj_y_ref, p.zone_groove_y_max - 0.012f, p.zone_groove_y_max, 1.0f, 0.0f);
            grv_raw = make_math_binary(g, node_type::multiply_float, grv_raw, grv_y_gate);
        }
        z_groove = make_clamp01(g, make_math_scale(g, grv_raw, p.zone_groove_strength));
        z_leeward = make_clamp01(g, make_math_scale(g, zone->leeward, p.zone_leeward_strength));
        OutputRef exp_base = zone->exposure;
        // Single grip suppression (07-golden-hat.md Sec 2.2: grip suppression applied ONCE!)
        if (p.zone_grip_strength > 1.0e-4f) {
            const auto grip_suppress = make_map_range(g, z_grip, 0.0f, 1.0f, 1.0f, 0.12f, true, "LINEAR");
            exp_base = make_math_binary(g, node_type::multiply_float, exp_base, grip_suppress);
        }
        if (hat_hist && p.hat07_runoff_strength > 1.0e-4f) {
            const auto wash_keep = make_map_range(
                g, make_math_scale(g, hat_hist->runoff_center, std::clamp(p.hat07_runoff_strength, 0.0f, 1.2f)),
                0.0f, 1.0f, 1.0f, 0.22f);
            exp_base = make_math_binary(g, node_type::multiply_float, exp_base, wash_keep);
        }
        z_exp = make_clamp01(g, make_math_scale(g, exp_base, p.zone_exposure_strength));
    }

    // Track Toksvig sub-pixel roughness variance (alpha_lost^2) folded back into BSDF roughness
    OutputRef toksvig_coat_var = make_const_float(g, 0.0f);
    OutputRef toksvig_body_var = make_const_float(g, 0.0f);

    // 3. Shared mineral/iron field (0.1-0.8 mm under-glaze specks; bursts sparsely into pinholes)
    std::optional<OutputRef> iron_v_shared;
    if (p.iron_strength > 1.0e-4f || p.pinhole_strength > 1.0e-4f) {
        iron_v_shared = make_voronoi(g, obj_p, std::max(p.iron_scale, 80.0f), "F1", 0.96f);
    }

    if (p.iron_strength > 1.0e-4f && iron_v_shared) {
        const auto keep_iron = make_footprint_keep(g, w_px, p.iron_feature_m, p.footprint_filter_scale);
        const auto iron_gate = make_map_range(
            g, make_noise(g, obj_p, 65.0f, 3.0f, 0.60f), 0.34f, 0.72f, 0.18f, 1.0f);
        const auto iron_dot = make_math_binary(
            g, node_type::multiply_float,
            make_map_range(g, *iron_v_shared, 0.0f, 0.165f, 1.0f, 0.0f),
            iron_gate);
        // Energy-conserving footprint filter: lerp(mean_area=0.018, iron_dot, keep_iron)
        const auto iron_filt = make_mix_float(
            g, keep_iron, make_const_float(g, 0.018f), iron_dot);
        const auto iron_w = make_clamp01(g, make_math_scale(g, iron_filt, p.iron_strength));
        // Warm kiln iron-oxide under-glaze tint (NO normal dimple -> stays beneath glossy coat!)
        const Vec3f iron_col{
            p.base_color.x * 0.24f,
            p.base_color.y * 0.16f,
            p.base_color.z * 0.12f};
        col = make_mix_color_const_b(g, iron_w, col, iron_col);
    }

    // 4. Firing bubbles & pinholes (0.2-1.5 mm): sparse independent bubbles + tiny fraction of deep iron bursts
    if (p.pinhole_strength > 1.0e-4f) {
        const auto keep_pin = make_footprint_keep(g, w_px, p.pinhole_feature_m, p.footprint_filter_scale);
        const auto pin_v = make_voronoi(g, obj_p, std::max(p.pinhole_scale, 50.0f), "F1", 0.97f);
        const auto pin_sparse = make_map_range(
            g, make_noise(g, obj_p, 42.0f, 3.0f, 0.58f), 0.54f, 0.70f, 0.0f, 1.0f);
        auto pin_raw = make_math_binary(
            g, node_type::multiply_float,
            make_map_range(g, pin_v, 0.0f, 0.12f, 1.0f, 0.0f),
            pin_sparse);
        if (iron_v_shared) {
            // Only the rare deepest iron pockets (<0.05) burst into surface micro-pinholes
            const auto iron_burst = make_math_binary(
                g, node_type::multiply_float,
                make_map_range(g, *iron_v_shared, 0.0f, 0.052f, 1.0f, 0.0f),
                make_map_range(g, melt_mod, 0.56f, 0.78f, 0.0f, 0.85f));
            pin_raw = make_math_binary(g, node_type::maximum_float, pin_raw, iron_burst);
        }
        // Energy-conserving color core
        const auto pin_col_m = make_clamp01(
            g, make_math_scale(
                   g, make_mix_float(g, keep_pin, make_const_float(g, 0.006f), pin_raw),
                   p.pinhole_strength));
        const Vec3f pin_dark{
            p.base_color.x * 0.15f,
            p.base_color.y * 0.10f,
            p.base_color.z * 0.08f};
        col = make_mix_color_const_b(g, make_math_scale(g, pin_col_m, 0.85f), col, pin_dark);

        // Local coat break & concave micro-crater normal deflection
        const auto pin_vis = make_math_scale(
            g, make_math_binary(g, node_type::multiply_float, pin_raw, keep_pin),
            p.pinhole_strength);
        coat_weight = make_math_binary(
            g, node_type::multiply_float, coat_weight,
            make_map_range(g, pin_col_m, 0.0f, 1.0f, 1.0f, 0.15f));
        if (p.pinhole_bump_strength > 1.0e-4f) {
            h_coat = make_math_binary(
                g, node_type::subtract_float, h_coat,
                make_math_scale(g, pin_vis, p.pinhole_bump_strength));
            h_body = make_math_binary(
                g, node_type::subtract_float, h_body,
                make_math_scale(g, pin_vis, p.pinhole_bump_strength * 1.15f));
            const auto keep2 = make_math_binary(g, node_type::multiply_float, keep_pin, keep_pin);
            const auto lost = make_math_binary(g, node_type::subtract_float, make_const_float(g, 1.0f), keep2);
            const float v2 = (p.toksvig_pin_rough * p.pinhole_strength) * (p.toksvig_pin_rough * p.pinhole_strength);
            toksvig_coat_var = make_math_binary(
                g, node_type::add_float, toksvig_coat_var, make_math_scale(g, lost, v2));
        }
    }

    // 5. Glaze orange-peel undulation (0.5-3 mm) — bends softbox edges into natural ceramic glints!
    if (p.peel_coat_bump > 1.0e-4f || p.peel_body_bump > 1.0e-4f || p.peel_rough_var > 1.0e-4f) {
        const auto keep_peel = make_footprint_keep(g, w_px, p.peel_feature_m, p.footprint_filter_scale);
        const auto peel_coarse = make_noise(g, obj_p, std::max(p.peel_scale, 60.0f), 2.2f, 0.46f, 0.18f);
        const auto peel_fine = make_noise(g, obj_p, std::max(p.peel_scale * 2.15f, 120.0f), 2.0f, 0.42f, 0.10f);
        const auto peel_h_raw = make_math_binary(
            g, node_type::add_float,
            make_math_scale(g, peel_coarse, 0.68f),
            make_math_scale(g, peel_fine, 0.32f));
        // Spatially varied melt amplitude (never sterile wallpaper!) and polished smoother in grip band
        auto peel_mod = make_map_range(g, melt_mod, 0.18f, 0.85f, 0.58f, 1.25f);
        if (zone && p.zone_grip_strength > 1.0e-4f) {
            const auto grip_smooth = make_map_range(g, z_grip, 0.0f, 1.0f, 1.0f, 0.42f, true, "LINEAR");
            peel_mod = make_math_binary(g, node_type::multiply_float, peel_mod, grip_smooth);
        }
        const auto peel_amp = make_math_binary(g, node_type::multiply_float, peel_mod, keep_peel);
        const auto peel_h = make_math_binary(g, node_type::multiply_float, peel_h_raw, peel_amp);

        if (p.peel_coat_bump > 1.0e-4f) {
            h_coat = make_math_binary(
                g, node_type::add_float, h_coat, make_math_scale(g, peel_h, p.peel_coat_bump));
            const auto keep2 = make_math_binary(g, node_type::multiply_float, keep_peel, keep_peel);
            const auto lost = make_math_binary(g, node_type::subtract_float, make_const_float(g, 1.0f), keep2);
            const float s_norm = std::min(p.peel_coat_bump / 0.80f, 2.0f);
            const float v2 = (p.toksvig_peel_rough * s_norm) * (p.toksvig_peel_rough * s_norm);
            toksvig_coat_var = make_math_binary(
                g, node_type::add_float, toksvig_coat_var, make_math_scale(g, lost, v2));
        }
        if (p.peel_body_bump > 1.0e-4f) {
            h_body = make_math_binary(
                g, node_type::add_float, h_body, make_math_scale(g, peel_h, p.peel_body_bump));
            const auto keep2 = make_math_binary(g, node_type::multiply_float, keep_peel, keep_peel);
            const auto lost = make_math_binary(g, node_type::subtract_float, make_const_float(g, 1.0f), keep2);
            const float s_norm = std::min(p.peel_body_bump / 0.80f, 2.0f);
            const float v2 = (p.toksvig_peel_rough * 0.7f * s_norm) * (p.toksvig_peel_rough * 0.7f * s_norm);
            toksvig_body_var = make_math_binary(
                g, node_type::add_float, toksvig_body_var, make_math_scale(g, lost, v2));
        }
        if (p.peel_rough_var > 1.0e-4f) {
            const auto r_delta = make_math_scale(
                g, make_math_binary(g, node_type::multiply_float,
                                    make_map_range(g, peel_h_raw, 0.20f, 0.80f, -1.0f, 1.0f),
                                    keep_peel),
                p.peel_rough_var);
            coat_rough = make_clamp_range(
                g, make_math_binary(g, node_type::add_float, coat_rough, r_delta), 0.02f, 0.94f);
        }
    }

    // 6. Clustered weathering micro-pits (1-5 mm): eroded patches leaving quiet intact zones!
    if (p.pit_strength > 1.0e-4f) {
        const auto keep_pit = make_footprint_keep(g, w_px, p.pit_feature_m, p.footprint_filter_scale);
        const auto cluster_n = make_noise(g, obj_p, std::max(p.pit_cluster_scale, 8.0f), 3.0f, 0.55f, 0.20f);
        auto cluster_m = make_map_range(g, cluster_n, 0.46f, 0.72f, 0.0f, 1.0f);
        if (zone) {
            if (p.zone_exposure_strength > 1.0e-4f) {
                cluster_m = make_clamp01(
                    g, make_math_binary(
                           g, node_type::add_float, cluster_m,
                           make_math_scale(g, z_exp, 0.58f)));
            }
            if (p.zone_leeward_strength > 1.0e-4f) {
                cluster_m = make_math_binary(
                    g, node_type::multiply_float, cluster_m,
                    make_map_range(g, z_leeward, 0.0f, 1.0f, 1.0f, 0.28f, true, "LINEAR"));
            }
            if (p.zone_grip_strength > 1.0e-4f) {
                cluster_m = make_math_binary(
                    g, node_type::multiply_float, cluster_m,
                    make_map_range(g, z_grip, 0.0f, 1.0f, 1.0f, 0.22f, true, "LINEAR"));
            }
        }
        // Slightly organic warp on pit positions so erosion pits aren't perfect circles
        const auto warp_n = make_noise(g, obj_p, 140.0f, 2.0f, 0.55f);
        const auto warp_v = g.add_node(node_type::combine_xyz, "PitWarpV");
        const auto warp_sc = g.add_node(node_type::vector_math, "PitWarpSc");
        const auto pit_p = g.add_node(node_type::vector_math, "PitPos");
        check(g.connect(warp_n, warp_v, "X") &&
                  g.connect(warp_n, warp_v, "Y") &&
                  g.connect(warp_n, warp_v, "Z") &&
                  g.set_property(warp_sc, "Operation", SocketValue::string("SCALE")) &&
                  g.connect({warp_v, "Vector"}, warp_sc, "A") &&
                  g.set_input(warp_sc, "Scale", SocketValue::floating(0.0022f)) &&
                  g.set_property(pit_p, "Operation", SocketValue::string("ADD")) &&
                  g.connect(obj_p, pit_p, "A") &&
                  g.connect({warp_sc, "Vector"}, pit_p, "B"),
              "pit_warp_06");
        const auto pit_v = make_voronoi(g, {pit_p, "Vector"}, std::max(p.pit_scale, 40.0f), "F1", 0.95f);
        const auto pit_raw = make_math_binary(
            g, node_type::multiply_float,
            make_map_range(g, pit_v, 0.0f, 0.29f, 1.0f, 0.0f),
            cluster_m);
        // Energy-conserving average pit mask (mean inside clusters ~0.13)
        const auto pit_mean = make_math_scale(g, cluster_m, 0.13f);
        const auto pit_filt = make_clamp01(
            g, make_math_scale(g, make_mix_float(g, keep_pit, pit_mean, pit_raw), p.pit_strength));
        const auto pit_vis = make_math_scale(
            g, make_math_binary(g, node_type::multiply_float, pit_raw, keep_pit), p.pit_strength);

        // Warm weathered umber-ochre oxidation inside shallow erosion pits (never bright chalk!)
        const Vec3f pit_col{
            p.base_color.x * 0.56f,
            p.base_color.y * 0.48f,
            p.base_color.z * 0.42f + 0.0045f};
        col = make_mix_color_const_b(g, make_math_scale(g, pit_filt, 0.55f), col, pit_col);

        // Matte roughness & coat reduction inside eroded pits
        if (p.pit_rough_boost > 1.0e-4f) {
            coat_rough = make_clamp_range(
                g, make_math_binary(g, node_type::add_float, coat_rough,
                                    make_math_scale(g, pit_filt, p.pit_rough_boost)),
                0.02f, 0.94f);
            body_rough = make_clamp_range(
                g, make_math_binary(g, node_type::add_float, body_rough,
                                    make_math_scale(g, pit_filt, p.pit_rough_boost * 0.85f)),
                0.04f, 0.96f);
        }
        coat_weight = make_math_binary(
            g, node_type::multiply_float, coat_weight,
            make_map_range(g, pit_filt, 0.0f, 1.0f, 1.0f, 0.42f));

        if (p.pit_coat_bump > 1.0e-4f) {
            h_coat = make_math_binary(
                g, node_type::subtract_float, h_coat,
                make_math_scale(g, pit_vis, p.pit_coat_bump));
            h_body = make_math_binary(
                g, node_type::subtract_float, h_body,
                make_math_scale(g, pit_vis, p.pit_coat_bump * 0.85f));
            const auto keep2 = make_math_binary(g, node_type::multiply_float, keep_pit, keep_pit);
            const auto lost = make_math_binary(g, node_type::subtract_float, make_const_float(g, 1.0f), keep2);
            const float s_norm = std::min(p.pit_coat_bump / 0.65f, 2.0f);
            const float v2 = (p.toksvig_pit_rough * p.pit_strength * s_norm) *
                             (p.toksvig_pit_rough * p.pit_strength * s_norm);
            toksvig_coat_var = make_math_binary(
                g, node_type::add_float, toksvig_coat_var,
                make_math_binary(g, node_type::multiply_float, make_math_scale(g, lost, v2), cluster_m));
        }
    }

    // 7. Patchy devitrification / matte fogging (10-60 mm) + 06C zoned exposure/leeward/grip/groove
    const auto fog_n = make_noise(g, obj_p, std::max(p.fog_scale, 6.0f), 3.8f, 0.58f, 0.25f);
    if (p.fog_strength > 1.0e-4f || (zone && p.zone_exposure_strength > 1.0e-4f)) {
        auto fog_m = make_math_scale(
            g, make_map_range(g, fog_n, 0.42f, 0.78f, 0.0f, 1.0f),
            std::clamp(p.fog_strength, 0.0f, 1.0f));
        if (zone && p.zone_exposure_strength > 1.0e-4f) {
            const auto exp_break = make_math_binary(
                g, node_type::multiply_float, z_exp,
                make_map_range(g, fog_n, 0.22f, 0.78f, 0.52f, 1.15f));
            fog_m = make_clamp01(
                g, make_math_binary(g, node_type::add_float, fog_m, exp_break));
        }
        if (zone && p.zone_leeward_strength > 1.0e-4f) {
            fog_m = make_math_binary(
                g, node_type::multiply_float, fog_m,
                make_map_range(g, z_leeward, 0.0f, 1.0f, 1.0f, 0.15f, true, "LINEAR"));
        }
        if (zone && p.zone_grip_strength > 1.0e-4f) {
            fog_m = make_math_binary(
                g, node_type::multiply_float, fog_m,
                make_map_range(g, z_grip, 0.0f, 1.0f, 1.0f, 0.10f, true, "LINEAR"));
        }
        // Weathered coastal matte glaze patina: slightly desaturated, NEVER bleached creamy white!
        const float y_base = 0.2126f * p.base_color.x + 0.7152f * p.base_color.y + 0.0722f * p.base_color.z;
        const Vec3f fog_col{
            p.base_color.x * 0.62f + y_base * 0.34f,
            p.base_color.y * 0.62f + y_base * 0.32f,
            p.base_color.z * 0.55f + y_base * 0.24f};
        col = make_mix_color_const_b(g, make_math_scale(g, fog_m, 0.38f), col, fog_col);
        coat_weight = make_math_binary(
            g, node_type::multiply_float, coat_weight,
            make_map_range(g, fog_m, 0.0f, 1.0f, 1.0f, 0.32f));
        coat_rough = make_clamp_range(
            g, make_math_binary(g, node_type::add_float, coat_rough, make_math_scale(g, fog_m, 0.16f)),
            0.02f, 0.94f);
        body_rough = make_clamp_range(
            g, make_math_binary(g, node_type::add_float, body_rough, make_math_scale(g, fog_m, 0.14f)),
            0.04f, 0.96f);
    }

    // 7b. 06C Sheltered leeward intact deeper-gloss old glaze
    if (zone && p.zone_leeward_strength > 1.0e-4f) {
        const Vec3f lee_col{
            p.base_color.x * 0.90f,
            p.base_color.y * 0.84f,
            p.base_color.z * 0.70f};
        col = make_mix_color_const_b(g, make_math_scale(g, z_leeward, 0.26f), col, lee_col);
        coat_weight = make_mix_float_const_b(
            g, make_math_scale(g, z_leeward, 0.65f), coat_weight,
            std::min(p.coat_weight + 0.18f, 0.84f));
        coat_rough = make_mix_float_const_b(
            g, make_math_scale(g, z_leeward, 0.60f), coat_rough,
            std::max(p.coat_roughness * 0.72f, 0.115f));
    }

    // 7c. 06C Narrow hand-grip burnished polish patch (pure gloss & smoothness contrast, zero dark tape stripe!)
    if (zone && p.zone_grip_strength > 1.0e-4f) {
        const Vec3f grip_col{
            std::min(p.base_color.x * 1.04f, 1.0f),
            std::min(p.base_color.y * 1.01f, 1.0f),
            p.base_color.z * 0.90f};
        col = make_mix_color_const_b(g, make_math_scale(g, z_grip, 0.16f), col, grip_col);
        coat_weight = make_mix_float_const_b(
            g, make_math_scale(g, z_grip, 0.85f), coat_weight,
            std::clamp(p.zone_grip_coat_weight, 0.40f, 0.96f));
        coat_rough = make_mix_float_const_b(
            g, make_math_scale(g, z_grip, 0.88f), coat_rough,
            std::clamp(p.zone_grip_coat_rough, 0.05f, 0.24f));
        body_rough = make_mix_float_const_b(
            g, make_math_scale(g, z_grip, 0.65f), body_rough,
            std::max(p.roughness * 0.72f, 0.22f));
    }

    // 7d. 06C Concave groove warm Beer-Lambert under-glaze amber pooling (NOT a black line!)
    if (zone && p.zone_groove_strength > 1.0e-4f) {
        const auto er = make_exp_neg(g, z_groove, p.zone_groove_tau_rgb.x, "Grv06ExpR");
        const auto eg = make_exp_neg(g, z_groove, p.zone_groove_tau_rgb.y, "Grv06ExpG");
        const auto eb = make_exp_neg(g, z_groove, p.zone_groove_tau_rgb.z, "Grv06ExpB");
        const auto att = g.add_node(node_type::combine_color, "Grv06Atten");
        const auto mul_c = g.add_node(node_type::multiply_color, "Grv06Mul");
        check(g.connect(er, att, "R") && g.connect(eg, att, "G") && g.connect(eb, att, "B") &&
                  g.connect(col, mul_c, "A") && g.connect({att, "Color"}, mul_c, "B") &&
                  g.set_input(mul_c, "Factor", SocketValue::floating(1.0f)),
              "groove_pool_06");
        col = {mul_c, "Color"};
        // Viscous pooled glaze in trough stays warm & slightly richer in coat
        coat_weight = make_mix_float_const_b(
            g, make_math_scale(g, z_groove, 0.45f), coat_weight,
            std::min(p.coat_weight + 0.14f, 0.85f));
        coat_rough = make_mix_float_const_b(
            g, make_math_scale(g, z_groove, 0.40f), coat_rough,
            std::max(p.coat_roughness * 0.80f, 0.12f));
    }

    // 7e. Experiment 07 non-overlapping craft history overlays (04C cracks, 04D fracture walls,
    //     05 rain runoff / grip rub-through / localized root-groove silt). Applied ONCE on yellow glaze!
    if (is_hat_07 && craft && obj_y_ref) {
        std::optional<OutputRef> crown_uv;
        std::optional<OutputRef> crown_y_gate;
        auto ensure_crown_uv_07 = [&]() {
            if (!crown_uv) {
                crown_uv = build_crown_map_uv_07(g, obj_p, *craft);
                crown_y_gate = make_map_range(
                    g, *obj_y_ref, craft->crown_map_y_min, craft->crown_map_y_min + 0.025f, 0.0f, 1.0f);
            }
        };

        // 04C: Structured 114 old + 20 post-impact extension cracks (ZERO legacy Voronoi crazing!)
        if (craft->crack_map_image_id != 0u) {
            ensure_crown_uv_07();
            const auto cm = sample_data_rgba_07(g, *crown_uv, craft->crack_map_image_id, "Hat07CrackMap");
            const auto cm_mask = make_math_binary(g, node_type::multiply_float, cm.exposure, *crown_y_gate);
            const auto cm_height = make_math_binary(g, node_type::multiply_float, cm.grip, *crown_y_gate);
            const auto depth_mod = make_math_add_const(g, make_math_scale(g, cm.leeward, 0.55f), 0.45f);
            const auto base_crack_w = make_math_scale(
                g, make_math_binary(g, node_type::multiply_float, cm_mask, depth_mod),
                std::clamp(craft->crack_map_darken, 0.0f, 0.75f));
            col = make_mix_color_const_b(g, base_crack_w, col, {0.115f, 0.056f, 0.010f});
            if (craft->fracture_crack_deposit > 1.0e-4f) {
                const auto old_gate = make_map_range(g, cm.groove, 0.30f, 0.65f, 0.0f, 1.0f);
                const auto dep_w = make_math_scale(
                    g, make_math_binary(g, node_type::multiply_float, cm_mask, old_gate),
                    std::clamp(craft->fracture_crack_deposit, 0.0f, 0.85f));
                col = make_mix_color_const_b(g, dep_w, col, {0.048f, 0.026f, 0.008f});
                body_rough = make_clamp_range(
                    g, make_math_binary(g, node_type::add_float, body_rough, make_math_scale(g, dep_w, 0.32f)),
                    0.04f, 0.96f);
            }
            if (craft->crack_map_bump_strength > 1.0e-4f) {
                h_body = make_math_binary(
                    g, node_type::subtract_float, h_body,
                    make_math_scale(g, cm_height, craft->crack_map_bump_strength));
            }
            if (craft->crack_map_coat_bump_strength > 1.0e-4f) {
                h_coat = make_math_binary(
                    g, node_type::subtract_float, h_coat,
                    make_math_scale(g, cm_height, craft->crack_map_coat_bump_strength));
            }
        }

        // 04D: Localized crown fracture sidewall roughness/coat/tint, foot crevice deposit & convex abrasion
        const bool has_04d =
            craft->fracture_attr_map_image_id != 0u &&
            (std::fabs(craft->fracture_sidewall_rough_delta) > 1.0e-4f ||
             std::fabs(craft->fracture_sidewall_coat_scale - 1.0f) > 1.0e-4f ||
             craft->fracture_sidewall_tint > 1.0e-4f ||
             craft->fracture_deposition > 1.0e-4f ||
             craft->fracture_abrasion > 1.0e-4f);
        if (has_04d) {
            ensure_crown_uv_07();
            const auto am = sample_data_rgba_07(g, *crown_uv, craft->fracture_attr_map_image_id, "Hat07FracAttr");
            const auto in_roi = make_math_binary(
                g, node_type::multiply_float, make_map_range(g, am.leeward, 0.12f, 0.38f, 0.0f, 1.0f), *crown_y_gate);
            const auto is_frag = make_math_binary(
                g, node_type::multiply_float, make_map_range(g, am.leeward, 0.78f, 0.92f, 0.0f, 1.0f), *crown_y_gate);
            const auto d2d_m = make_map_range(g, am.exposure, 0.0f, 1.0f, -0.012f, 0.012f, false, "LINEAR");
            const auto abs_d2d = make_abs_float_06(g, d2d_m);
            const auto near_wall = make_map_range(g, abs_d2d, 0.0028f, 0.0068f, 1.0f, 0.0f);
            const auto non_top = make_map_range(g, build_geom_normal_z_06(g), 0.74f, 0.94f, 1.0f, 0.0f);
            const auto sidewall_mask = make_math_binary(
                g, node_type::multiply_float, non_top, make_math_binary(g, node_type::multiply_float, in_roi, near_wall));
            const auto y_bis = make_map_range(g, am.groove, 0.0f, 1.0f, 0.390f, 0.425f, false, "LINEAR");
            const auto depth_ratio = make_map_range(
                g, make_math_binary(g, node_type::subtract_float, make_math_add_const(g, y_bis, 0.006f), *obj_y_ref),
                0.0f, 0.006f, 0.0f, 1.0f, true, "LINEAR");
            const auto foot_crevice = make_math_binary(
                g, node_type::multiply_float, make_map_range(g, depth_ratio, 0.52f, 0.95f, 0.0f, 1.0f), sidewall_mask);
            const auto concave_m = make_math_binary(
                g, node_type::multiply_float, make_map_range(g, am.grip, 0.20f, 0.47f, 1.0f, 0.0f), in_roi);
            const auto convex_m = make_math_binary(
                g, node_type::multiply_float, make_map_range(g, am.grip, 0.53f, 0.80f, 0.0f, 1.0f), in_roi);
            const auto lip_band = make_math_binary(
                g, node_type::multiply_float, make_map_range(g, abs_d2d, 0.0008f, 0.0042f, 1.0f, 0.0f),
                make_math_binary(g, node_type::multiply_float, make_map_range(g, depth_ratio, 0.0f, 0.38f, 1.0f, 0.0f), in_roi));

            coat_weight = make_math_binary(
                g, node_type::multiply_float, coat_weight,
                make_map_range(g, sidewall_mask, 0.0f, 1.0f, 1.0f, std::clamp(craft->fracture_sidewall_coat_scale, 0.0f, 1.0f), true, "LINEAR"));
            if (std::fabs(craft->fracture_sidewall_rough_delta) > 1.0e-4f) {
                body_rough = make_clamp_range(
                    g, make_math_binary(g, node_type::add_float, body_rough,
                                        make_math_scale(g, sidewall_mask, craft->fracture_sidewall_rough_delta)),
                    0.04f, 0.96f);
            }
            if (craft->fracture_sidewall_tint > 1.0e-4f) {
                col = make_mix_color_const_b(
                    g, make_math_scale(g, sidewall_mask, std::clamp(craft->fracture_sidewall_tint, 0.0f, 0.65f)),
                    col, {0.52f, 0.36f, 0.13f});
            }
            if (craft->fracture_deposition > 1.0e-4f) {
                const auto trap_raw = make_clamp01(
                    g, make_math_binary(g, node_type::add_float, make_math_scale(g, foot_crevice, 0.92f),
                                        make_math_scale(g, make_math_binary(g, node_type::multiply_float, concave_m, near_wall), 0.85f)));
                const auto dep_m = make_math_scale(g, trap_raw, std::clamp(craft->fracture_deposition, 0.0f, 1.0f));
                col = make_mix_color_const_b(g, make_math_scale(g, dep_m, 0.68f), col, {0.11f, 0.075f, 0.036f});
                body_rough = make_clamp_range(
                    g, make_math_binary(g, node_type::add_float, body_rough, make_math_scale(g, dep_m, 0.34f)),
                    0.04f, 0.96f);
                coat_weight = make_math_binary(
                    g, node_type::multiply_float, coat_weight, make_map_range(g, dep_m, 0.0f, 1.0f, 1.0f, 0.14f));
            }
            if (craft->fracture_abrasion > 1.0e-4f) {
                const auto wear_raw = make_clamp01(
                    g, make_math_binary(g, node_type::add_float,
                                        make_math_binary(g, node_type::multiply_float, convex_m, lip_band),
                                        make_math_scale(g, make_math_binary(g, node_type::multiply_float, is_frag, lip_band), 0.72f)));
                const auto wear_m = make_math_scale(g, wear_raw, std::clamp(craft->fracture_abrasion, 0.0f, 1.0f));
                col = make_mix_color_const_b(g, make_math_scale(g, wear_m, 0.42f), col, {0.48f, 0.36f, 0.20f});
                body_rough = make_clamp_range(
                    g, make_math_binary(g, node_type::add_float, body_rough, make_math_scale(g, wear_m, 0.26f)),
                    0.04f, 0.96f);
                coat_weight = make_math_binary(
                    g, node_type::multiply_float, coat_weight, make_map_range(g, wear_m, 0.0f, 1.0f, 1.0f, 0.18f));
            }
        }

        // 05 Non-overlapping history: Rain runoff washed track + mineral tide-lines, grip rub-through, crevice silt
        if (hat_hist) {
            const auto fine_break = make_noise(g, obj_p, 38.0f, 4.0f, 0.62f, 0.18f);
            if (p.hat07_runoff_strength > 1.0e-4f) {
                const auto r_ctr = make_clamp01(g, make_math_scale(g, hat_hist->runoff_center, p.hat07_runoff_strength));
                const auto r_rim = make_clamp01(
                    g, make_math_scale(
                           g, make_math_binary(g, node_type::multiply_float, hat_hist->runoff_rim,
                                               make_map_range(g, fine_break, 0.22f, 0.78f, 0.45f, 1.15f)),
                           p.hat07_runoff_strength));
                // Washed stream center slightly cleans glaze sheen (kept authentic aged ceramic, NOT fresh wax!)
                coat_rough = make_mix_float_const_b(
                    g, make_math_scale(g, r_ctr, 0.55f), coat_rough, std::max(p.coat_roughness * 0.70f, 0.14f));
                coat_weight = make_mix_float_const_b(
                    g, make_math_scale(g, r_ctr, 0.50f), coat_weight, std::min(p.coat_weight + 0.18f, 0.72f));
                // Dark mineral tide-line borders & runoff silt fans (matte)
                col = make_mix_color_const_b(g, make_math_scale(g, r_rim, 0.72f), col, {0.105f, 0.065f, 0.026f});
                body_rough = make_clamp_range(
                    g, make_math_binary(g, node_type::add_float, body_rough, make_math_scale(g, r_rim, 0.44f)),
                    0.04f, 0.96f);
                coat_rough = make_clamp_range(
                    g, make_math_binary(g, node_type::add_float, coat_rough, make_math_scale(g, r_rim, 0.32f)),
                    0.02f, 0.94f);
                coat_weight = make_math_binary(
                    g, node_type::multiply_float, coat_weight, make_map_range(g, r_rim, 0.0f, 1.0f, 1.0f, 0.10f));
            }
            if (p.hat07_rub_strength > 1.0e-4f) {
                const auto g_rub = make_clamp01(
                    g, make_math_scale(
                           g, make_math_binary(g, node_type::multiply_float, hat_hist->grip_rub,
                                               make_map_range(g, fine_break, 0.25f, 0.78f, 0.55f, 1.15f)),
                           p.hat07_rub_strength));
                col = make_mix_color_const_b(g, make_math_scale(g, g_rub, 0.62f), col, {0.50f, 0.36f, 0.17f});
                body_rough = make_clamp_range(
                    g, make_math_binary(g, node_type::add_float, body_rough, make_math_scale(g, g_rub, 0.42f)),
                    0.04f, 0.96f);
                coat_weight = make_math_binary(
                    g, node_type::multiply_float, coat_weight, make_map_range(g, g_rub, 0.0f, 1.0f, 1.0f, 0.16f));
            }
            if (p.hat07_deposit_strength > 1.0e-4f) {
                auto dep_w = hat_hist->crevice_deposit;
                if (p.zone_grip_strength > 1.0e-4f) {
                    dep_w = make_math_binary(
                        g, node_type::multiply_float, dep_w,
                        make_map_range(g, z_grip, 0.0f, 1.0f, 1.0f, 0.12f));
                }
                if (p.hat07_runoff_strength > 1.0e-4f) {
                    dep_w = make_math_binary(
                        g, node_type::multiply_float, dep_w,
                        make_map_range(g, make_math_scale(g, hat_hist->runoff_center, p.hat07_runoff_strength),
                                       0.0f, 1.0f, 1.0f, 0.22f));
                }
                const auto dep_m = make_clamp01(
                    g, make_math_scale(
                           g, make_math_binary(g, node_type::multiply_float, dep_w,
                                               make_map_range(g, fine_break, 0.22f, 0.78f, 0.50f, 1.15f)),
                           p.hat07_deposit_strength));
                // Warm coastal grey-brown matte ash/silt (distinct from glassy groove_depth amber pooling!)
                col = make_mix_color_const_b(g, make_math_scale(g, dep_m, 0.78f), col, {0.165f, 0.125f, 0.072f});
                body_rough = make_clamp_range(
                    g, make_math_binary(g, node_type::add_float, body_rough, make_math_scale(g, dep_m, 0.52f)),
                    0.04f, 0.96f);
                coat_rough = make_clamp_range(
                    g, make_math_binary(g, node_type::add_float, coat_rough, make_math_scale(g, dep_m, 0.38f)),
                    0.02f, 0.94f);
                coat_weight = make_math_binary(
                    g, node_type::multiply_float, coat_weight, make_map_range(g, dep_m, 0.0f, 1.0f, 1.0f, 0.05f));
            }
        }
    }

    // 8. Fold analytical Toksvig sub-pixel bump variance into effective roughness
    const auto cr2 = make_math_binary(g, node_type::multiply_float, coat_rough, coat_rough);
    coat_rough = make_clamp_range(
        g, make_sqrt(g, make_math_binary(g, node_type::add_float, cr2, toksvig_coat_var), "ToksvigCR"),
        0.02f, 0.94f);
    const auto br2 = make_math_binary(g, node_type::multiply_float, body_rough, body_rough);
    body_rough = make_clamp_range(
        g, make_sqrt(g, make_math_binary(g, node_type::add_float, br2, toksvig_body_var), "ToksvigBR"),
        0.04f, 0.96f);
    coat_weight = make_clamp01(g, coat_weight);

    OutputRef body_n = make_const_float(g, 0.0f);
    OutputRef coat_n = make_const_float(g, 0.0f);
    if (need_normals) {
        body_n = make_bump(
            g, h_body, std::clamp(p.macro_body_bump_strength, 0.02f, 0.45f),
            std::max(p.macro_bump_distance, 0.0008f));
        coat_n = make_bump(
            g, h_coat, std::clamp(p.macro_coat_bump_strength, 0.02f, 0.35f),
            std::max(p.macro_bump_distance * 0.85f, 0.0008f));
    }

    return {
        .base_color = col,
        .body_rough = body_rough,
        .coat_rough = coat_rough,
        .coat_weight = coat_weight,
        .body_normal = body_n,
        .coat_normal = coat_n};
}

} // namespace

ShaderGraph build_aged_glaze_06_graph(
    const AgedGlaze06Params &p, const CeramicMaterialParams *craft) {
    ShaderGraph g;
    const auto ev = eval_aged_glaze_06_fields(g, p, craft, true);
    const auto bsdf = g.add_node(node_type::principled_bsdf, "AgedGlaze06Principled");
    check(g.connect(ev.base_color, bsdf, "BaseColor") &&
              g.set_input(bsdf, "Metallic", SocketValue::floating(p.metallic)) &&
              g.connect(ev.body_rough, bsdf, "Roughness") &&
              g.set_input(bsdf, "DiffuseRoughness", SocketValue::floating(0.40f)) &&
              g.set_input(bsdf, "SubsurfaceWeight", SocketValue::floating(0.0f)) &&
              g.set_input(bsdf, "IOR", SocketValue::floating(p.ior)) &&
              g.set_input(bsdf, "SpecularIORLevel", SocketValue::floating(p.specular_ior_level)) &&
              g.connect(ev.coat_weight, bsdf, "CoatWeight") &&
              g.connect(ev.coat_rough, bsdf, "CoatRoughness") &&
              g.set_input(bsdf, "CoatIOR", SocketValue::floating(p.coat_ior)) &&
              g.set_input(bsdf, "CoatTint", SocketValue::color(p.coat_tint)) &&
              g.connect(ev.body_normal, bsdf, "Normal") &&
              g.connect(ev.coat_normal, bsdf, "CoatNormal"),
          "aged_glaze_06_bsdf");
    g.set_root(ShaderDomain::surface, OutputRef{bsdf, "Closure"});
    return g;
}

ShaderGraph build_aged_glaze_06_bsdf_diag_graph(
    const AgedGlaze06Params &p, bool is_legacy_a0, const CeramicMaterialParams *craft) {
    ShaderGraph g;
    const auto em = g.add_node(node_type::emission, "Glaze06BsdfDiagOut");
    if (p.archetype == "MAT_STUDIO_SWEEP") {
        check(g.set_input(em, "Color", SocketValue::color({0.0f, 0.0f, 0.0f})) &&
                  g.set_input(em, "Strength", SocketValue::floating(1.0f)),
              "bsdf_diag_floor");
        g.set_root(ShaderDomain::surface, OutputRef{em, "Closure"});
        return g;
    }

    if (is_legacy_a0) {
        // Exact mirror of ceramic_materials.cpp A0 base roughness / coat mapping (historical inputs OFF)
        const auto obj_attr = g.add_node(node_type::attribute, "HFObjectPA0");
        check(g.set_property(obj_attr, "Attribute", SocketValue::string("hf:object_p")), "a0_obj_p");
        const OutputRef obj_p{obj_attr, "Vector"};
        const auto prox_attr = g.add_node(node_type::attribute, "HFPhaseProxA0");
        check(g.set_property(prox_attr, "Attribute", SocketValue::string("hf:phase_proximity")), "a0_prox");

        const auto flow_map = g.add_node(node_type::mapping, "A0FlowMap");
        check(g.connect(obj_p, flow_map, "Vector") &&
                  g.set_input(flow_map, "Scale", SocketValue::vector({1.35f, 0.72f, 1.35f})),
              "a0_flow_map");
        const auto macro_n = make_noise(g, {flow_map, "Vector"}, 7.5f, 4.0f, 0.56f, 0.24f);
        const auto fine_brush = make_noise(g, obj_p, std::max(p.a0_brush_scale, 30.0f), 4.0f, 0.58f);
        const auto edge_patina = make_map_range(
            g, {prox_attr, "Fac"}, 0.0004f, std::max(p.a0_edge_patina_width, 0.005f),
            std::clamp(p.a0_edge_patina_strength, 0.0f, 0.55f), 0.0f);

        const auto body_rough = make_map_range(
            g, make_math_binary(g, node_type::add_float,
                                make_math_scale(g, fine_brush, 0.6f),
                                make_math_scale(g, edge_patina, 0.45f)),
            0.0f, 1.0f, std::max(p.roughness - 0.06f, 0.12f), std::min(p.roughness + 0.12f, 0.56f));
        const auto coat_rough = make_map_range(
            g, make_math_binary(g, node_type::add_float,
                                make_math_scale(g, macro_n, 0.60f),
                                make_math_scale(g, edge_patina, 0.45f)),
            0.0f, 1.0f, std::max(p.coat_roughness * 0.72f, 0.055f),
            std::min(p.coat_roughness * 1.65f, 0.22f));
        const auto cw = make_const_float(g, std::clamp(p.coat_weight, 0.0f, 1.0f));
        const auto comb = g.add_node(node_type::combine_color, "A0BsdfComb");
        check(g.connect(body_rough, comb, "R") &&
                  g.connect(coat_rough, comb, "G") &&
                  g.connect(cw, comb, "B") &&
                  g.connect({comb, "Color"}, em, "Color") &&
                  g.set_input(em, "Strength", SocketValue::floating(1.0f)),
              "a0_bsdf_diag");
        g.set_root(ShaderDomain::surface, OutputRef{em, "Closure"});
        return g;
    }

    const auto ev = eval_aged_glaze_06_fields(g, p, craft, false);
    const auto comb = g.add_node(node_type::combine_color, "G06BsdfComb");
    check(g.connect(ev.body_rough, comb, "R") &&
              g.connect(ev.coat_rough, comb, "G") &&
              g.connect(ev.coat_weight, comb, "B") &&
              g.connect({comb, "Color"}, em, "Color") &&
              g.set_input(em, "Strength", SocketValue::floating(1.0f)),
          "g06_bsdf_diag");
    g.set_root(ShaderDomain::surface, OutputRef{em, "Closure"});
    return g;
}

ShaderGraph build_aged_glaze_06_zones_diag_graph(
    const AgedGlaze06Params &p, const CeramicMaterialParams *craft) {
    ShaderGraph g;
    const auto em = g.add_node(node_type::emission, "Glaze06ZonesDiagOut");
    const bool is_hat_07 = (p.archetype == "MAT_GOLDEN_GLAZE_07");
    if (p.archetype == "MAT_STUDIO_SWEEP" || (!is_hat_07 && p.zone_map_image_id == 0u)) {
        check(g.set_input(em, "Color", SocketValue::color({0.04f, 0.04f, 0.045f})) &&
                  g.set_input(em, "Strength", SocketValue::floating(1.0f)),
              "zones_diag_bg");
        g.set_root(ShaderDomain::surface, OutputRef{em, "Closure"});
        return g;
    }
    const auto obj_attr = g.add_node(node_type::attribute, "HFObjectPZ06");
    check(g.set_property(obj_attr, "Attribute", SocketValue::string("hf:object_p")), "z_obj_p");
    const auto sep_p = g.add_node(node_type::separate_xyz, "Z06XYZ");
    check(g.connect({obj_attr, "Color"}, sep_p, "Vector"), "z06_sep");
    SampledZoneRgba z{};
    if (is_hat_07) {
        if (!craft) {
            throw std::runtime_error{"MAT_GOLDEN_GLAZE_07 zones diag requires craft parameters"};
        }
        SampledHat07History dummy_hist{};
        sample_hat_07_zones_once(g, {sep_p, "X"}, {sep_p, "Y"}, {sep_p, "Z"}, *craft, z, dummy_hist);
    } else {
        const auto uv = build_coupon_zone_uv(g, {sep_p, "X"}, {sep_p, "Z"}, p);
        z = sample_zone_map_06(g, uv, p.zone_map_image_id);
        if (p.zone_groove_y_max < 0.90f) {
            const auto y_gate = make_map_range(
                g, {sep_p, "Y"}, p.zone_groove_y_max - 0.012f, p.zone_groove_y_max, 1.0f, 0.0f);
            z.groove = make_math_binary(g, node_type::multiply_float, z.groove, y_gate);
        }
    }
    const auto comb = g.add_node(node_type::combine_color, "Z06Comb");
    check(g.connect(z.exposure, comb, "R") &&
              g.connect(z.grip, comb, "G") &&
              g.connect(z.groove, comb, "B") &&
              g.connect({comb, "Color"}, em, "Color") &&
              g.set_input(em, "Strength", SocketValue::floating(1.0f)),
          "z06_em");
    g.set_root(ShaderDomain::surface, OutputRef{em, "Closure"});
    return g;
}

} // namespace psycles::apps::hf
