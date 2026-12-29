#include "ceramic_materials.h"

#include <psycles/compiler/graph/core_nodes.h>

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace psycles::apps::hf {
namespace {

using namespace psycles::compiler;
using namespace psycles::scene;

void check(bool ok, const char *what) {
    if (!ok) {
        throw std::runtime_error(std::string{"ShaderGraph build failed at "} + what);
    }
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

[[nodiscard]] OutputRef make_mix_color(
    ShaderGraph &g, OutputRef factor, OutputRef a, OutputRef b) {
    const auto n = g.add_node(node_type::mix_color, "MixColor");
    check(g.set_property(n, "BlendMode", SocketValue::string("MIX")) &&
              g.set_property(n, "ClampFactor", SocketValue::boolean(true)) &&
              g.set_property(n, "ClampResult", SocketValue::boolean(true)) &&
              g.connect(factor, n, "Factor") &&
              g.connect(a, n, "A") &&
              g.connect(b, n, "B"),
          "mix_color");
    return {n, "Color"};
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

[[nodiscard]] OutputRef make_const_color(ShaderGraph &g, Vec3f c) {
    const auto n = g.add_node(node_type::constant_color, "ConstColor");
    check(g.set_input(n, "Color", SocketValue::color(c)), "const_color");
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

[[nodiscard]] OutputRef make_math_binary(
    ShaderGraph &g, const char *node_t, OutputRef a, OutputRef b) {
    const auto n = g.add_node(node_t, "MathBin");
    check(g.connect(a, n, "A") && g.connect(b, n, "B"), "math_binary");
    return {n, "Value"};
}

[[nodiscard]] OutputRef make_math_scale(
    ShaderGraph &g, OutputRef a, float s) {
    const auto n = g.add_node(node_type::multiply_float, "ScaleFloat");
    check(g.connect(a, n, "A") && g.set_input(n, "B", SocketValue::floating(s)), "math_scale");
    return {n, "Value"};
}

[[nodiscard]] OutputRef make_math_add_const(
    ShaderGraph &g, OutputRef a, float b) {
    const auto n = g.add_node(node_type::add_float, "AddConst");
    check(g.connect(a, n, "A") && g.set_input(n, "B", SocketValue::floating(b)), "math_add_const");
    return {n, "Value"};
}

[[nodiscard]] OutputRef make_clamp01(ShaderGraph &g, OutputRef a) {
    return make_map_range(g, a, 0.0f, 1.0f, 0.0f, 1.0f, true, "LINEAR");
}

[[nodiscard]] OutputRef make_abs_float(ShaderGraph &g, OutputRef a) {
    return make_math_binary(g, node_type::maximum_float, a, make_math_scale(g, a, -1.0f));
}

[[nodiscard]] OutputRef make_mix_float(
    ShaderGraph &g, OutputRef factor, OutputRef a, OutputRef b) {
    const auto t = make_clamp01(g, factor);
    const auto diff = make_math_binary(g, node_type::subtract_float, b, a);
    return make_math_binary(g, node_type::add_float, a,
                            make_math_binary(g, node_type::multiply_float, t, diff));
}

[[nodiscard]] OutputRef make_mix_float_const(
    ShaderGraph &g, OutputRef factor, float a, float b) {
    return make_map_range(g, factor, 0.0f, 1.0f, a, b, true, "LINEAR");
}

struct SampledDataRgba {
    OutputRef r;
    OutputRef g;
    OutputRef b;
    OutputRef a;
};

[[nodiscard]] OutputRef build_crown_map_uv(
    ShaderGraph &g, OutputRef obj_p, const CeramicMaterialParams &p) {
    const auto du = g.add_node(node_type::vector_math, "CrownDotU");
    const auto dv = g.add_node(node_type::vector_math, "CrownDotV");
    check(g.set_property(du, "Operation", SocketValue::string("DOT_PRODUCT")) &&
              g.connect(obj_p, du, "A") &&
              g.set_input(du, "B", SocketValue::vector(p.crown_map_eu)) &&
              g.set_property(dv, "Operation", SocketValue::string("DOT_PRODUCT")) &&
              g.connect(obj_p, dv, "A") &&
              g.set_input(dv, "B", SocketValue::vector(p.crown_map_ev)),
          "crown_dot_uv");
    const float ext = std::max(p.crown_map_extent_m, 0.01f);
    const auto u_tex = make_map_range(g, {du, "Value"}, -ext, ext, 0.0f, 1.0f, false, "LINEAR");
    const auto v_tex = make_map_range(g, {dv, "Value"}, -ext, ext, 0.0f, 1.0f, false, "LINEAR");
    const auto uv = g.add_node(node_type::combine_xyz, "CrownMapUV");
    check(g.connect(u_tex, uv, "X") &&
              g.connect(v_tex, uv, "Y") &&
              g.set_input(uv, "Z", SocketValue::floating(0.0f)),
          "crown_map_uv");
    return {uv, "Vector"};
}

[[nodiscard]] SampledDataRgba sample_craft_data_map(
    ShaderGraph &g, OutputRef uv, std::uint64_t image_id, const char *label) {
    const auto img = g.add_node(node_type::image_texture, label);
    const auto sep = g.add_node(node_type::separate_color, "CraftMapSep");
    check(g.connect(uv, img, "Vector") &&
              g.set_property(img, "Image", SocketValue::unsigned_integer(image_id)) &&
              g.set_property(img, "Interpolation", SocketValue::string("Linear")) &&
              g.set_property(img, "Extension", SocketValue::string("CLIP")) &&
              g.set_property(img, "Projection", SocketValue::string("FLAT")) &&
              g.set_property(img, "ProjectionBlend", SocketValue::floating(0.0f)) &&
              g.set_property(img, "ColorSpace", SocketValue::string("Non-Color")) &&
              g.set_property(img, "UnassociateAlpha", SocketValue::boolean(false)) &&
              g.set_property(sep, "Mode", SocketValue::string("RGB")) &&
              g.connect({img, "Color"}, sep, "Color"),
          label);
    return {{sep, "R"}, {sep, "G"}, {sep, "B"}, {img, "Alpha"}};
}

[[nodiscard]] OutputRef build_geom_normal_z(ShaderGraph &g) {
    const auto geom = g.add_node(node_type::geometry, "GeomNode");
    const auto n2v = g.add_node(node_type::normal_to_vector, "GeomN2V");
    const auto dotz = g.add_node(node_type::vector_math, "GeomDotZ");
    check(g.connect({geom, "GeometricNormal"}, n2v, "Normal") &&
              g.set_property(dotz, "Operation", SocketValue::string("DOT_PRODUCT")) &&
              g.connect({n2v, "Vector"}, dotz, "A") &&
              g.set_input(dotz, "B", SocketValue::vector({0.0f, 0.0f, 1.0f})),
          "geom_normal_z");
    return {dotz, "Value"};
}

// Experiment 05: Pole-free, seam-free continuous full-hat meridian-disk UV from hf:object_p.
// Maps crown pole (r=0) -> (0.5, 0.5) identically to (x, z) with zero pole singularity,
// flows smoothly over shoulder & cylinder into root groove & rolled brim without any seam.
[[nodiscard]] OutputRef build_hat_meridian_disk_uv(
    ShaderGraph &g, OutputRef sep_p_x, OutputRef sep_p_y, OutputRef sep_p_z, float r_max_m) {
    const auto x2 = make_math_binary(g, node_type::multiply_float, sep_p_x, sep_p_x);
    const auto z2 = make_math_binary(g, node_type::multiply_float, sep_p_z, sep_p_z);
    const auto r2 = make_math_binary(g, node_type::add_float, x2, z2);
    const auto r_n = g.add_node(node_type::math, "HatDiskR");
    check(g.set_property(r_n, "Operation", SocketValue::string("SQRT")) &&
              g.set_property(r_n, "Clamp", SocketValue::boolean(false)) &&
              g.connect(r2, r_n, "A"),
          "hat_disk_r");
    const OutputRef r{r_n, "Value"};

    const auto t_crown = make_map_range(g, sep_p_y, 0.355f, 0.405f, 0.0f, 1.0f, true, "SMOOTHSTEP");
    const auto r_floor = make_map_range(g, t_crown, 0.0f, 1.0f, 0.165f, 0.0f, true, "LINEAR");
    const auto diff_r = make_math_binary(g, node_type::subtract_float, r_floor, r);
    const auto add_r_n = g.add_node(node_type::maximum_float, "HatDiskAddR");
    check(g.connect(diff_r, add_r_n, "A") &&
              g.set_input(add_r_n, "B", SocketValue::floating(0.0f)),
          "hat_disk_add_r");
    const auto add_y = make_map_range(g, sep_p_y, 0.375f, -0.225f, 0.0f, 0.600f, true, "LINEAR");
    const auto s_extra = make_math_binary(g, node_type::add_float, {add_r_n, "Value"}, add_y);

    const auto r_safe_n = g.add_node(node_type::maximum_float, "HatDiskRSafe");
    check(g.connect(r, r_safe_n, "A") &&
              g.set_input(r_safe_n, "B", SocketValue::floating(1.0e-4f)),
          "hat_disk_rsafe");
    const auto ratio_n = g.add_node(node_type::math, "HatDiskRatio");
    check(g.set_property(ratio_n, "Operation", SocketValue::string("DIVIDE")) &&
              g.set_property(ratio_n, "Clamp", SocketValue::boolean(false)) &&
              g.connect(s_extra, ratio_n, "A") &&
              g.connect({r_safe_n, "Value"}, ratio_n, "B"),
          "hat_disk_ratio");
    const auto scale = make_math_add_const(g, {ratio_n, "Value"}, 1.0f);
    const auto u_m = make_math_binary(g, node_type::multiply_float, sep_p_x, scale);
    const auto v_m = make_math_binary(g, node_type::multiply_float, sep_p_z, scale);

    const float rm = std::max(r_max_m, 0.25f);
    const auto u_tex = make_map_range(g, u_m, -rm, rm, 0.0f, 1.0f, false, "LINEAR");
    const auto v_tex = make_map_range(g, v_m, -rm, rm, 0.0f, 1.0f, false, "LINEAR");
    const auto uv = g.add_node(node_type::combine_xyz, "HatMeridianUV");
    check(g.connect(u_tex, uv, "X") &&
              g.connect(v_tex, uv, "Y") &&
              g.set_input(uv, "Z", SocketValue::floating(0.0f)),
          "hat_meridian_uv");
    return {uv, "Vector"};
}

[[nodiscard]] OutputRef make_bump(
    ShaderGraph &g, OutputRef height, float strength, float distance,
    std::optional<OutputRef> base_normal = std::nullopt) {
    const auto n = g.add_node(node_type::bump, "Bump");
    check(g.connect(height, n, "Height") &&
              g.set_input(n, "Strength", SocketValue::floating(strength)) &&
              g.set_input(n, "Distance", SocketValue::floating(distance)) &&
              g.set_input(n, "FilterWidth", SocketValue::floating(0.1f)),
          "bump");
    if (base_normal) {
        check(g.connect(*base_normal, n, "Normal"), "bump_normal");
    }
    return {n, "Normal"};
}

// High-craft hand-dipped crackled ochre stoneware glaze (N1.png bottom-right hat hero material)
[[nodiscard]] ShaderGraph build_crackled_glaze_graph(const CeramicMaterialParams &p) {
    ShaderGraph g;

    // 1. Object-space coordinates (exact HF Y-up local space with full Bump derivatives)
    //    and phase-boundary proximity (exact distance to exposed clay chips).
    const auto obj_attr = g.add_node(node_type::attribute, "HFObjectP");
    check(g.set_property(obj_attr, "Attribute", SocketValue::string("hf:object_p")), "hf:object_p");
    const OutputRef obj_p{obj_attr, "Vector"};

    const auto prox_attr = g.add_node(node_type::attribute, "HFPhaseProx");
    check(g.set_property(prox_attr, "Attribute", SocketValue::string("hf:phase_proximity")), "hf:phase_proximity");
    const OutputRef prox{prox_attr, "Fac"};

    // 2. Gravity-driven kiln glaze pooling (no nested AO rays inside shade_surface:
    //    true 8-bounce path tracing supplies exact cavity darkening while gravity Y-flow
    //    + organic hand-dipped thickness variation pools caramelized amber in the brim
    //    trough and crown-brim valley, cutting PTX size 3x and speeding renders ~15x!).
    const auto sep_p = g.add_node(node_type::separate_xyz, "ObjPXYZ");
    check(g.connect({obj_attr, "Color"}, sep_p, "Vector"), "glaze_sep_xyz");
    // Lower brim trough (y ~ 0.04..0.14m) collects deeper pooled glaze than the top crown
    const auto valley_y = make_map_range(g, {sep_p, "Y"}, 0.055f, 0.26f, 0.85f, 0.0f);

    // 3. Macro kiln tone variation (organic hand-dipped ochre glaze thickness mottling)
    const auto flow_map = g.add_node(node_type::mapping, "GlazeFlowMap");
    check(g.connect(obj_p, flow_map, "Vector") &&
              g.set_input(flow_map, "Scale", SocketValue::vector({1.35f, 0.72f, 1.35f})),
          "glaze_flow_map");
    const auto macro_n = make_noise(g, {flow_map, "Vector"}, 7.5f, 4.0f, 0.56f, 0.24f);

    // Warm sunlit golden highlight where hand-dipped glaze pulls thin over convex shoulders
    const Vec3f thin_gold{
        std::min(p.base_color.x * 1.16f, 1.0f),
        std::min(p.base_color.y * 1.14f, 1.0f),
        std::min(p.base_color.z * 0.92f, 1.0f)};
    const auto thin_factor = make_map_range(g, macro_n, 0.54f, 0.88f, 0.0f, 0.42f);
    auto col = make_mix_color_const_b(g, thin_factor, make_const_color(g, p.base_color), thin_gold);
    if (p.pooling_strength > 0.0f) {
        const auto pooling_w = make_map_range(
            g, make_math_binary(g, node_type::add_float,
                                make_math_scale(g, valley_y, 0.48f),
                                make_math_scale(g, macro_n, 0.65f)),
            0.30f, 0.94f, 0.0f, std::clamp(p.pooling_strength * 0.95f, 0.0f, 0.82f));
        col = make_mix_color_const_b(g, pooling_w, col, p.pooling_color);
    }

    // 4. Fine kiln mineral speckles embedded in the glaze
    const auto speck_v = make_voronoi(g, obj_p, std::max(p.speckle_scale, 48.0f), "F1", 0.94f);
    const auto speck_mask = make_map_range(
        g, speck_v, 0.0f, 0.16f, std::clamp(p.speckle_strength, 0.0f, 0.55f), 0.0f);
    col = make_mix_color_const_b(g, speck_mask, col, {0.14f, 0.062f, 0.010f});

    // 5. Delicate hairline ceramic crazing (organically modulated so crackles vary naturally)
    const auto craze_warp_n = make_noise(g, obj_p, 11.0f, 3.0f, 0.5f);
    const auto craze_offset = g.add_node(node_type::vector_math, "CrazeWarp");
    const auto craze_s2v = g.add_node(node_type::combine_xyz, "CrazeVec");
    check(g.connect(craze_warp_n, craze_s2v, "X") &&
              g.connect(craze_warp_n, craze_s2v, "Y") &&
              g.connect(craze_warp_n, craze_s2v, "Z") &&
              g.set_property(craze_offset, "Operation", SocketValue::string("SCALE")) &&
              g.connect({craze_s2v, "Vector"}, craze_offset, "A") &&
              g.set_input(craze_offset, "Scale", SocketValue::floating(0.010f)),
          "craze_warp");
    const auto craze_p = g.add_node(node_type::vector_math, "CrazePos");
    check(g.set_property(craze_p, "Operation", SocketValue::string("ADD")) &&
              g.connect(obj_p, craze_p, "A") &&
              g.connect({craze_offset, "Vector"}, craze_p, "B"),
          "craze_pos");
    const auto craze_d = make_voronoi(g, {craze_p, "Vector"}, std::max(p.crackle_scale, 24.0f),
                                      "DISTANCE_TO_EDGE", 0.96f);
    const auto craze_raw = make_map_range(
        g, craze_d, 0.0f, std::max(p.crackle_width, 0.013f), 1.0f, 0.0f);
    const auto craze_mod = make_map_range(g, macro_n, 0.20f, 0.78f, 0.35f, 1.0f);
    const auto craze_line = make_math_binary(g, node_type::multiply_float, craze_raw, craze_mod);
    const auto craze_col_w = make_math_scale(g, craze_line, std::clamp(p.crackle_darken, 0.0f, 0.55f));
    col = make_mix_color_const_b(g, craze_col_w, col, {0.22f, 0.105f, 0.018f});

    // 6. Subtle caramelized kiln-amber glaze-break rim driven by exact `hf:phase_proximity`
    const auto edge_patina = make_map_range(
        g, prox, 0.0004f, std::max(p.edge_patina_width, 0.005f),
        std::clamp(p.edge_patina_strength, 0.0f, 0.55f), 0.0f);
    col = make_mix_color_const_b(g, edge_patina, col, p.edge_patina_color);

    // 6b. Experiment 02: thickness-driven linear RGB Beer-Lambert base attenuation
    //     (applies ONLY to intact yellow glaze BaseColor; leaves clearcoat, roughness,
    //     crazing, edge patina, exposed clay, and 6 mm baseline calibration untouched).
    const bool use_optical_pool =
        p.optical_pool_force_eval ||
        (p.optical_pool_ratio > 0.0f && p.optical_pool_ref_m > 1.0e-7f &&
         (p.optical_pool_tau_rgb.x > 0.0f ||
          p.optical_pool_tau_rgb.y > 0.0f ||
          p.optical_pool_tau_rgb.z > 0.0f));
    if (use_optical_pool) {
        const auto sd_attr = g.add_node(node_type::attribute, "HFSculptDepth");
        check(g.set_property(sd_attr, "Attribute", SocketValue::string("hf:sculpt_depth")),
              "glaze_sculpt_depth");
        const float depth_for_unit_w =
            p.optical_pool_ref_m / std::max(p.optical_pool_ratio, 1.0e-6f);
        const auto w_pool = make_map_range(
            g, {sd_attr, "Fac"}, 0.0f, std::max(depth_for_unit_w, 1.0e-6f),
            0.0f, 1.0f, true, "LINEAR");
        auto make_exp_neg = [&](float tau, const char *label) -> OutputRef {
            const auto neg_wt = make_math_scale(g, w_pool, -std::max(tau, 0.0f));
            const auto ex = g.add_node(node_type::math, label);
            check(g.set_property(ex, "Operation", SocketValue::string("EXPONENT")) &&
                      g.set_property(ex, "Clamp", SocketValue::boolean(false)) &&
                      g.connect(neg_wt, ex, "A"),
                  label);
            return {ex, "Value"};
        };
        const auto att_comb = g.add_node(node_type::combine_color, "OpticalPoolAtten");
        check(g.connect(make_exp_neg(p.optical_pool_tau_rgb.x, "PoolExpR"), att_comb, "R") &&
                  g.connect(make_exp_neg(p.optical_pool_tau_rgb.y, "PoolExpG"), att_comb, "G") &&
                  g.connect(make_exp_neg(p.optical_pool_tau_rgb.z, "PoolExpB"), att_comb, "B"),
              "optical_pool_atten");
        const auto mul_col = g.add_node(node_type::multiply_color, "OpticalPoolMul");
        check(g.connect(col, mul_col, "A") &&
                  g.connect({att_comb, "Color"}, mul_col, "B") &&
                  g.set_input(mul_col, "Factor", SocketValue::floating(1.0f)),
              "optical_pool_mul");
        col = {mul_col, "Color"};
    }

    // 6c. Experiment 03B: independent root-groove optical pooling driven by hf:groove_depth
    //     Supports both dispersive warm Beer-Lambert and exact per-pixel linear-luminance
    //     matched neutral control (`groove_pool_neutral_match_y`).
    const bool use_groove_pool =
        p.groove_pool_force_eval ||
        (p.groove_pool_ref_m > 1.0e-7f &&
         (p.groove_pool_tau_rgb.x > 0.0f ||
          p.groove_pool_tau_rgb.y > 0.0f ||
          p.groove_pool_tau_rgb.z > 0.0f));
    if (use_groove_pool) {
        const auto gd_attr = g.add_node(node_type::attribute, "HFGrooveDepth");
        check(g.set_property(gd_attr, "Attribute", SocketValue::string("hf:groove_depth")),
              "glaze_groove_depth");
        const auto w_grv = make_map_range(
            g, {gd_attr, "Fac"}, 0.0f, std::max(p.groove_pool_ref_m, 1.0e-6f),
            0.0f, 1.0f, true, "LINEAR");
        auto make_grv_exp = [&](float tau, const char *label) -> OutputRef {
            const auto neg_wt = make_math_scale(g, w_grv, -std::max(tau, 0.0f));
            const auto ex = g.add_node(node_type::math, label);
            check(g.set_property(ex, "Operation", SocketValue::string("EXPONENT")) &&
                      g.set_property(ex, "Clamp", SocketValue::boolean(false)) &&
                      g.connect(neg_wt, ex, "A"),
                  label);
            return {ex, "Value"};
        };
        const auto er = make_grv_exp(p.groove_pool_tau_rgb.x, "GrvExpR");
        const auto eg = make_grv_exp(p.groove_pool_tau_rgb.y, "GrvExpG");
        const auto eb = make_grv_exp(p.groove_pool_tau_rgb.z, "GrvExpB");
        if (p.groove_pool_neutral_match_y) {
            // Exact per-pixel linear Rec.709 luminance match:
            //   Y0 = 0.2126*R + 0.7152*G + 0.0722*B
            //   Y1 = 0.2126*R*eR + 0.7152*G*eG + 0.0722*B*eB
            //   col_out = col * (Y1 / max(Y0, 1e-6))
            const auto sep_c = g.add_node(node_type::separate_color, "GrvSepBase");
            check(g.connect(col, sep_c, "Color"), "grv_sep_base");
            const OutputRef cr{sep_c, "R"};
            const OutputRef cg{sep_c, "G"};
            const OutputRef cb{sep_c, "B"};
            const auto y0_rg = make_math_binary(
                g, node_type::add_float,
                make_math_scale(g, cr, 0.2126f),
                make_math_scale(g, cg, 0.7152f));
            const auto y0 = make_math_binary(
                g, node_type::add_float, y0_rg, make_math_scale(g, cb, 0.0722f));
            const auto y0_safe_n = g.add_node(node_type::maximum_float, "GrvY0Safe");
            check(g.connect(y0, y0_safe_n, "A") &&
                      g.set_input(y0_safe_n, "B", SocketValue::floating(1.0e-6f)),
                  "grv_y0_safe");
            const auto wr = make_math_binary(g, node_type::multiply_float, cr, er);
            const auto wg = make_math_binary(g, node_type::multiply_float, cg, eg);
            const auto wb = make_math_binary(g, node_type::multiply_float, cb, eb);
            const auto y1_rg = make_math_binary(
                g, node_type::add_float,
                make_math_scale(g, wr, 0.2126f),
                make_math_scale(g, wg, 0.7152f));
            const auto y1 = make_math_binary(
                g, node_type::add_float, y1_rg, make_math_scale(g, wb, 0.0722f));
            const auto ratio_n = g.add_node(node_type::math, "GrvLumRatio");
            check(g.set_property(ratio_n, "Operation", SocketValue::string("DIVIDE")) &&
                      g.set_property(ratio_n, "Clamp", SocketValue::boolean(true)) &&
                      g.connect(y1, ratio_n, "A") &&
                      g.connect({y0_safe_n, "Value"}, ratio_n, "B"),
                  "grv_lum_ratio");
            const auto att_comb = g.add_node(node_type::combine_color, "GrvNeutralAtten");
            check(g.connect({ratio_n, "Value"}, att_comb, "R") &&
                      g.connect({ratio_n, "Value"}, att_comb, "G") &&
                      g.connect({ratio_n, "Value"}, att_comb, "B"),
                  "grv_neutral_atten");
            const auto mul_col = g.add_node(node_type::multiply_color, "GrvNeutralMul");
            check(g.connect(col, mul_col, "A") &&
                      g.connect({att_comb, "Color"}, mul_col, "B") &&
                      g.set_input(mul_col, "Factor", SocketValue::floating(1.0f)),
                  "grv_neutral_mul");
            col = {mul_col, "Color"};
        } else {
            const auto att_comb = g.add_node(node_type::combine_color, "GrvWarmAtten");
            check(g.connect(er, att_comb, "R") &&
                      g.connect(eg, att_comb, "G") &&
                      g.connect(eb, att_comb, "B"),
                  "grv_warm_atten");
            const auto mul_col = g.add_node(node_type::multiply_color, "GrvWarmMul");
            check(g.connect(col, mul_col, "A") &&
                      g.connect({att_comb, "Color"}, mul_col, "B") &&
                      g.set_input(mul_col, "Factor", SocketValue::floating(1.0f)),
                  "grv_warm_mul");
            col = {mul_col, "Color"};
        }
    }

    // 7. Wheel-thrown horizontal pottery rings + hand-molded wobble for authentic clay-under-glaze bump
    const auto ring_map = g.add_node(node_type::mapping, "WheelRingMap");
    check(g.connect(obj_p, ring_map, "Vector") &&
              g.set_input(ring_map, "Scale", SocketValue::vector({1.0f, 8.0f, 1.0f})),
          "wheel_ring_map");
    const auto wheel_rings = make_noise(g, {ring_map, "Vector"}, 11.0f, 3.0f, 0.45f);
    const auto clay_wobble = make_noise(g, obj_p, 13.0f, 3.0f, 0.46f);
    const auto fine_brush = make_noise(g, obj_p, std::max(p.brush_scale, 30.0f), 4.0f, 0.58f);

    const float craze_body_w = p.crackle_bump_strength > 0.0f ? 0.30f : 0.0f;
    const float craze_coat_w = p.crackle_bump_strength > 0.0f ? 0.14f : 0.0f;

    // Underglaze surface height: wheel rings + hand wobble + fine glaze texture - delicate crackle groove
    auto h_body = make_math_binary(
        g, node_type::add_float,
        make_math_binary(g, node_type::add_float,
                         make_math_scale(g, clay_wobble, 0.52f),
                         make_math_scale(g, wheel_rings, 0.24f)),
        make_math_binary(g, node_type::subtract_float,
                         make_math_scale(g, fine_brush, 0.18f),
                         make_math_scale(g, craze_line, craze_body_w)));

    // Separate glossy clear-glaze CoatNormal: smoother viscous melt over the clay, bending softboxes organically!
    auto h_coat = make_math_binary(
        g, node_type::subtract_float,
        make_math_binary(g, node_type::add_float,
                         make_math_scale(g, clay_wobble, 0.72f),
                         make_math_scale(g, wheel_rings, 0.18f)),
        make_math_scale(g, craze_line, craze_coat_w));

    // 8. Spatially varying roughness (satin ceramic body + crisp-yet-organic clearcoat glaze)
    auto body_rough = make_map_range(
        g, make_math_binary(g, node_type::add_float,
                            make_math_scale(g, fine_brush, 0.6f),
                            make_math_scale(g, edge_patina, 0.45f)),
        0.0f, 1.0f, std::max(p.roughness - 0.06f, 0.12f), std::min(p.roughness + 0.12f, 0.56f));
    auto coat_rough = make_map_range(
        g, make_math_binary(g, node_type::add_float,
                            make_math_scale(g, macro_n, 0.60f),
                            make_math_scale(g, edge_patina, 0.45f)),
        0.0f, 1.0f, std::max(p.coat_roughness * 0.72f, 0.055f),
        std::min(p.coat_roughness * 1.65f, 0.22f));

    std::optional<OutputRef> crown_uv;
    std::optional<OutputRef> crown_y_gate;
    auto ensure_crown_uv = [&]() {
        if (!crown_uv) {
            crown_uv = build_crown_map_uv(g, obj_p, p);
            crown_y_gate = make_map_range(
                g, {sep_p, "Y"}, p.crown_map_y_min, p.crown_map_y_min + 0.025f, 0.0f, 1.0f);
        }
    };

    // 8b. Experiment 04C: Structured 2D CrackNetwork map (R=mask, G=bump_height, B=age, A=depth)
    if (p.crack_map_image_id != 0u) {
        ensure_crown_uv();
        const auto cm = sample_craft_data_map(g, *crown_uv, p.crack_map_image_id, "CrackMapTex");
        const auto cm_mask = make_math_binary(g, node_type::multiply_float, cm.r, *crown_y_gate);
        const auto cm_height = make_math_binary(g, node_type::multiply_float, cm.g, *crown_y_gate);
        const auto depth_mod = make_math_add_const(g, make_math_scale(g, cm.a, 0.55f), 0.45f);
        const auto base_crack_w = make_math_scale(
            g, make_math_binary(g, node_type::multiply_float, cm_mask, depth_mod),
            std::clamp(p.crack_map_darken, 0.0f, 0.75f));
        col = make_mix_color_const_b(g, base_crack_w, col, {0.19f, 0.090f, 0.016f});

        // 04D: Mineral & coastal-soot deposition selectively darkens OLD cracks (age > 0.35),
        // leaving fresh post-impact extension cracks (age ~ 0.05) sharp and clean!
        if (p.fracture_crack_deposit > 1.0e-4f) {
            const auto old_gate = make_map_range(g, cm.b, 0.30f, 0.65f, 0.0f, 1.0f);
            const auto dep_w = make_math_scale(
                g, make_math_binary(g, node_type::multiply_float, cm_mask, old_gate),
                std::clamp(p.fracture_crack_deposit, 0.0f, 0.85f));
            col = make_mix_color_const_b(g, dep_w, col, {0.068f, 0.036f, 0.012f});
            body_rough = make_clamp01(
                g, make_math_binary(g, node_type::add_float, body_rough, make_math_scale(g, dep_w, 0.35f)));
        }

        if (p.crack_map_bump_strength > 1.0e-4f) {
            h_body = make_math_binary(
                g, node_type::subtract_float, h_body,
                make_math_scale(g, cm_height, p.crack_map_bump_strength));
        }
        if (p.crack_map_coat_bump_strength > 1.0e-4f) {
            h_coat = make_math_binary(
                g, node_type::subtract_float, h_coat,
                make_math_scale(g, cm_height, p.crack_map_coat_bump_strength));
        }
    }

    // 8c. Experiment 04D: Geometry-driven fracture-history material fields on glaze
    //     Strictly driven by (d_2d, geom_normal_z, depth_ratio, fragment_id, boundary_curvature).
    std::optional<OutputRef> coat_weight_dyn;
    const bool has_04d_glaze =
        p.fracture_attr_map_image_id != 0u &&
        (std::fabs(p.fracture_sidewall_rough_delta) > 1.0e-4f ||
         std::fabs(p.fracture_sidewall_coat_scale - 1.0f) > 1.0e-4f ||
         p.fracture_sidewall_tint > 1.0e-4f ||
         p.fracture_deposition > 1.0e-4f ||
         p.fracture_abrasion > 1.0e-4f);
    if (has_04d_glaze) {
        ensure_crown_uv();
        const auto am = sample_craft_data_map(
            g, *crown_uv, p.fracture_attr_map_image_id, "FractureAttrGlazeTex");
        const auto in_roi = make_math_binary(
            g, node_type::multiply_float,
            make_map_range(g, am.a, 0.12f, 0.38f, 0.0f, 1.0f), *crown_y_gate);
        const auto is_frag = make_math_binary(
            g, node_type::multiply_float,
            make_map_range(g, am.a, 0.78f, 0.92f, 0.0f, 1.0f), *crown_y_gate);

        // Signed 2D distance to fracture boundary (m): R = 0.5 + d_2d / 0.024
        const auto d2d_m = make_map_range(g, am.r, 0.0f, 1.0f, -0.012f, 0.012f, false, "LINEAR");
        const auto abs_d2d = make_abs_float(g, d2d_m);
        const auto near_wall = make_map_range(g, abs_d2d, 0.0028f, 0.0068f, 1.0f, 0.0f);

        // Physical 3D sidewall isolation via world/object vertical GeometricNormal (Z in Psycles == Y in HF)
        const auto geom_nz = build_geom_normal_z(g);
        const auto non_top = make_map_range(g, geom_nz, 0.74f, 0.94f, 1.0f, 0.0f);
        const auto sidewall_mask = make_math_binary(
            g, node_type::multiply_float, non_top,
            make_math_binary(g, node_type::multiply_float, in_roi, near_wall));

        // Exact 3D depth_ratio in [0=top glaze lip .. 1=bisque weld foot]
        const auto y_bis = make_map_range(g, am.b, 0.0f, 1.0f, 0.390f, 0.425f, false, "LINEAR");
        const auto y_top = make_math_add_const(g, y_bis, 0.006f);
        const auto depth_ratio = make_map_range(
            g, make_math_binary(g, node_type::subtract_float, y_top, {sep_p, "Y"}),
            0.0f, 0.006f, 0.0f, 1.0f, true, "LINEAR");
        const auto upper_frac = make_map_range(g, depth_ratio, 0.0f, 0.55f, 1.0f, 0.0f);
        const auto foot_crevice = make_math_binary(
            g, node_type::multiply_float,
            make_map_range(g, depth_ratio, 0.52f, 0.95f, 0.0f, 1.0f), sidewall_mask);

        // Concave notch (< 0.48) vs convex promontory (> 0.52) from compiled boundary_curvature
        const auto concave_m = make_math_binary(
            g, node_type::multiply_float, make_map_range(g, am.g, 0.20f, 0.47f, 1.0f, 0.0f), in_roi);
        const auto convex_m = make_math_binary(
            g, node_type::multiply_float, make_map_range(g, am.g, 0.53f, 0.80f, 0.0f, 1.0f), in_roi);
        const auto lip_band = make_math_binary(
            g, node_type::multiply_float,
            make_map_range(g, abs_d2d, 0.0008f, 0.0042f, 1.0f, 0.0f),
            make_math_binary(g, node_type::multiply_float,
                             make_map_range(g, depth_ratio, 0.0f, 0.38f, 1.0f, 0.0f), in_roi));

        // Micro-crystalline conchoidal grain strictly on broken sidewall
        const auto frac_micro = make_noise(g, obj_p, 240.0f, 4.0f, 0.65f);
        auto cw_factor = make_mix_float_const(
            g, sidewall_mask, 1.0f, std::clamp(p.fracture_sidewall_coat_scale, 0.0f, 1.0f));

        // D1: Independent fracture sidewall roughness, vitreous interior tint & micro-fracture grain
        if (std::fabs(p.fracture_sidewall_rough_delta) > 1.0e-4f) {
            const auto sw_r_shift = make_math_scale(
                g, make_math_binary(
                       g, node_type::multiply_float, sidewall_mask,
                       make_math_add_const(g, make_math_scale(g, depth_ratio, 0.35f), 0.78f)),
                p.fracture_sidewall_rough_delta);
            body_rough = make_clamp01(
                g, make_math_binary(g, node_type::add_float, body_rough, sw_r_shift));
            h_body = make_math_binary(
                g, node_type::add_float, h_body,
                make_math_scale(
                    g, make_math_binary(g, node_type::multiply_float, sidewall_mask, frac_micro),
                    0.26f));
        }
        if (p.fracture_sidewall_tint > 1.0e-4f) {
            const auto tint_w = make_math_scale(
                g, make_math_binary(
                       g, node_type::multiply_float, sidewall_mask,
                       make_math_add_const(g, make_math_scale(g, upper_frac, 0.35f), 0.65f)),
                std::clamp(p.fracture_sidewall_tint, 0.0f, 0.70f));
            col = make_mix_color_const_b(g, tint_w, col, {0.76f, 0.56f, 0.21f});
        }

        // D3: Localized deposition strictly in concave corners, fracture foot crevices & shard foot
        if (p.fracture_deposition > 1.0e-4f) {
            const auto concave_wall = make_math_binary(g, node_type::multiply_float, concave_m, near_wall);
            const auto trap_raw = make_clamp01(
                g, make_math_binary(
                       g, node_type::add_float,
                       make_math_scale(g, foot_crevice, 0.92f),
                       make_math_binary(
                           g, node_type::add_float,
                           make_math_scale(g, concave_wall, 0.88f),
                           make_math_scale(g, make_math_binary(g, node_type::multiply_float, is_frag, foot_crevice), 0.45f))));
            const auto noise_mod = make_math_add_const(g, make_math_scale(g, fine_brush, 0.45f), 0.55f);
            const auto dep_m = make_math_scale(
                g, make_math_binary(g, node_type::multiply_float, trap_raw, noise_mod),
                std::clamp(p.fracture_deposition, 0.0f, 1.0f));
            col = make_mix_color_const_b(g, make_math_scale(g, dep_m, 0.72f), col, {0.15f, 0.105f, 0.052f});
            body_rough = make_clamp01(
                g, make_math_binary(g, node_type::add_float, body_rough, make_math_scale(g, dep_m, 0.36f)));
            cw_factor = make_math_binary(
                g, node_type::multiply_float, cw_factor,
                make_map_range(g, dep_m, 0.0f, 1.0f, 1.0f, 0.12f));
        }

        // D5: Convex lip & residual-shard edge abrasion (worn matte pale rim in Aged state)
        if (p.fracture_abrasion > 1.0e-4f) {
            const auto wear_raw = make_clamp01(
                g, make_math_binary(
                       g, node_type::add_float,
                       make_math_binary(g, node_type::multiply_float, convex_m, lip_band),
                       make_math_binary(
                           g, node_type::add_float,
                           make_math_scale(g, make_math_binary(g, node_type::multiply_float, is_frag, lip_band), 0.72f),
                           make_math_scale(g, sidewall_mask, 0.32f))));
            const auto wear_m = make_math_scale(g, wear_raw, std::clamp(p.fracture_abrasion, 0.0f, 1.0f));
            col = make_mix_color_const_b(g, make_math_scale(g, wear_m, 0.46f), col, {0.67f, 0.54f, 0.33f});
            body_rough = make_clamp01(
                g, make_math_binary(g, node_type::add_float, body_rough, make_math_scale(g, wear_m, 0.28f)));
            cw_factor = make_math_binary(
                g, node_type::multiply_float, cw_factor,
                make_map_range(g, wear_m, 0.0f, 1.0f, 1.0f, 0.15f));
        }

        coat_weight_dyn = make_math_scale(g, cw_factor, std::clamp(p.coat_weight, 0.0f, 1.0f));
    }

    // 8d. Experiment 05: Full-hat continuous 3D Weathering & Usage History on Yellow Glaze
    //     Separate non-uniform material responses to shared (exposure, runoff, grip, deposit, mottle).
    const bool has_05_glaze =
        (p.weather_env_map_image_id != 0u || p.weather_wear_map_image_id != 0u) &&
        (p.weather_exposure_strength > 1.0e-4f || p.weather_runoff_strength > 1.0e-4f ||
         p.weather_grip_strength > 1.0e-4f || p.weather_deposit_strength > 1.0e-4f ||
         p.weather_mottle_strength > 1.0e-4f || p.weather_pinhole_strength > 1.0e-4f);
    if (has_05_glaze) {
        const auto w_uv = build_hat_meridian_disk_uv(
            g, {sep_p, "X"}, {sep_p, "Y"}, {sep_p, "Z"}, p.weather_map_r_max_m);
        const auto fine_break = make_noise(g, obj_p, 38.0f, 4.0f, 0.62f, 0.18f);
        const auto micro_haze = make_noise(g, obj_p, 115.0f, 4.0f, 0.68f);

        OutputRef cw_cur = coat_weight_dyn.value_or(
            make_map_range(g, macro_n, 0.0f, 1.0f,
                           std::clamp(p.coat_weight, 0.0f, 1.0f),
                           std::clamp(p.coat_weight, 0.0f, 1.0f), true, "LINEAR"));

        std::optional<SampledDataRgba> env_s;
        std::optional<SampledDataRgba> wear_s;
        if (p.weather_env_map_image_id != 0u) {
            env_s = sample_craft_data_map(g, w_uv, p.weather_env_map_image_id, "WeatherEnvGlaze");
        }
        if (p.weather_wear_map_image_id != 0u) {
            wear_s = sample_craft_data_map(g, w_uv, p.weather_wear_map_image_id, "WeatherWearGlaze");
        }

        // Large-scale 50-100 mm glaze kiln/aging tonal mottling (rich amber <-> sun-bleached straw)
        if (wear_s && p.weather_mottle_strength > 1.0e-4f) {
            const auto deep_w = make_math_scale(
                g, make_map_range(g, wear_s->a, 0.45f, 0.04f, 0.0f, 1.0f),
                std::clamp(p.weather_mottle_strength * 0.72f, 0.0f, 0.85f));
            const auto pale_w = make_math_scale(
                g, make_map_range(g, wear_s->a, 0.55f, 0.96f, 0.0f, 1.0f),
                std::clamp(p.weather_mottle_strength * 0.62f, 0.0f, 0.80f));
            col = make_mix_color_const_b(g, deep_w, col, {0.30f, 0.088f, 0.0014f});
            col = make_mix_color_const_b(g, pale_w, col, {0.72f, 0.41f, 0.068f});
        }

        // Windward exposure: patchy de-glossing/fogging, sea-salt sun-bleaching & sparse pinholes
        // Actively suppressed inside the central washed rain-runoff channel and hand-polished grip!
        if (env_s && p.weather_exposure_strength > 1.0e-4f) {
            auto exp_eff = env_s->r;
            if (p.weather_runoff_strength > 1.0e-4f) {
                const auto wash_keep = make_map_range(
                    g, make_math_scale(g, env_s->g, std::clamp(p.weather_runoff_strength, 0.0f, 1.2f)),
                    0.0f, 1.0f, 1.0f, 0.18f);
                exp_eff = make_math_binary(g, node_type::multiply_float, exp_eff, wash_keep);
            }
            if (wear_s && p.weather_grip_strength > 1.0e-4f) {
                const auto grip_keep = make_map_range(
                    g, make_math_scale(g, wear_s->r, std::clamp(p.weather_grip_strength, 0.0f, 1.2f)),
                    0.0f, 1.0f, 1.0f, 0.12f);
                exp_eff = make_math_binary(g, node_type::multiply_float, exp_eff, grip_keep);
            }
            const auto exp_patch = make_clamp01(
                g, make_math_scale(
                       g, make_math_binary(
                              g, node_type::multiply_float, exp_eff,
                              make_map_range(g, fine_break, 0.24f, 0.76f, 0.48f, 1.15f)),
                       p.weather_exposure_strength));
            // Sun-bleached chalky coastal ochre haze (NOT black dirt!)
            col = make_mix_color_const_b(
                g, make_math_scale(g, exp_patch, 0.48f), col, {0.66f, 0.43f, 0.145f});
            // Strong specular break: drops CoatWeight & raises CoatRoughness/BodyRoughness!
            cw_cur = make_math_binary(
                g, node_type::multiply_float, cw_cur,
                make_map_range(g, exp_patch, 0.0f, 1.0f, 1.0f, 0.16f));
            coat_rough = make_clamp01(
                g, make_math_binary(g, node_type::add_float, coat_rough, make_math_scale(g, exp_patch, 0.34f)));
            body_rough = make_clamp01(
                g, make_math_binary(g, node_type::add_float, body_rough, make_math_scale(g, exp_patch, 0.34f)));
            h_coat = make_math_binary(
                g, node_type::add_float, h_coat,
                make_math_scale(g, make_math_binary(g, node_type::multiply_float, exp_patch, micro_haze), 0.38f));

            // Sparse kiln/sea-salt weathering pinholes strictly in exposed crown/shoulder glaze
            if (p.weather_pinhole_strength > 1.0e-4f) {
                const auto pin_v = make_voronoi(g, obj_p, 82.0f, "F1", 0.96f);
                const auto pin_dot = make_map_range(g, pin_v, 0.0f, 0.115f, 1.0f, 0.0f);
                const auto pin_m = make_math_scale(
                    g, make_math_binary(g, node_type::multiply_float, pin_dot, exp_patch),
                    std::clamp(p.weather_pinhole_strength, 0.0f, 1.0f));
                col = make_mix_color_const_b(g, make_math_scale(g, pin_m, 0.72f), col, {0.14f, 0.068f, 0.014f});
                h_body = make_math_binary(g, node_type::subtract_float, h_body, make_math_scale(g, pin_m, 0.85f));
                h_coat = make_math_binary(g, node_type::subtract_float, h_coat, make_math_scale(g, pin_m, 0.65f));
                cw_cur = make_math_binary(
                    g, node_type::multiply_float, cw_cur, make_map_range(g, pin_m, 0.0f, 1.0f, 1.0f, 0.05f));
            }
        }

        // Rain runoff on impervious glaze: narrow washed glossy center + dark mineral tide-lines
        if (env_s && p.weather_runoff_strength > 1.0e-4f) {
            const auto r_ctr = make_clamp01(
                g, make_math_scale(g, env_s->g, p.weather_runoff_strength));
            const auto r_rim = make_clamp01(
                g, make_math_scale(
                       g, make_math_binary(
                              g, node_type::multiply_float, env_s->b,
                              make_map_range(g, fine_break, 0.22f, 0.78f, 0.45f, 1.15f)),
                       p.weather_runoff_strength));
            // Washed center reveals slightly cleaner glossy honey glaze
            col = make_mix_color_const_b(
                g, make_math_scale(g, r_ctr, 0.24f), col, {0.62f, 0.27f, 0.012f});
            coat_rough = make_mix_float(
                g, make_math_scale(g, r_ctr, 0.72f), coat_rough,
                make_map_range(g, r_ctr, 0.0f, 1.0f, 0.11f, 0.075f));
            cw_cur = make_mix_float(
                g, make_math_scale(g, r_ctr, 0.65f), cw_cur,
                make_map_range(g, r_ctr, 0.0f, 1.0f, 0.85f, 0.90f));
            // Tide-line mineral borders & root-groove terminal silt puddles (chalky matte!)
            col = make_mix_color_const_b(
                g, make_math_scale(g, r_rim, 0.76f), col, {0.145f, 0.095f, 0.042f});
            body_rough = make_clamp01(
                g, make_math_binary(g, node_type::add_float, body_rough, make_math_scale(g, r_rim, 0.48f)));
            coat_rough = make_clamp01(
                g, make_math_binary(g, node_type::add_float, coat_rough, make_math_scale(g, r_rim, 0.35f)));
            cw_cur = make_math_binary(
                g, node_type::multiply_float, cw_cur, make_map_range(g, r_rim, 0.0f, 1.0f, 1.0f, 0.08f));
        }

        // Left-hand grip wear: outer convex polish (high gloss, rich hand oil) + rub-through rim + suppressed dust
        if (wear_s && p.weather_grip_strength > 1.0e-4f) {
            const auto g_pol = make_clamp01(g, make_math_scale(g, wear_s->r, p.weather_grip_strength));
            const auto g_rub = make_clamp01(
                g, make_math_scale(
                       g, make_math_binary(
                              g, node_type::multiply_float, wear_s->g,
                              make_map_range(g, micro_haze, 0.25f, 0.78f, 0.55f, 1.15f)),
                       p.weather_grip_strength));
            // Hand-oil polish: richer warm honey sheen & mirror-smooth clearcoat
            col = make_mix_color_const_b(
                g, make_math_scale(g, g_pol, 0.34f), col, {0.42f, 0.145f, 0.0025f});
            coat_rough = make_mix_float(
                g, make_math_scale(g, g_pol, 0.85f), coat_rough,
                make_map_range(g, g_pol, 0.0f, 1.0f, 0.095f, 0.048f));
            body_rough = make_mix_float(
                g, make_math_scale(g, g_pol, 0.72f), body_rough,
                make_map_range(g, g_pol, 0.0f, 1.0f, 0.24f, 0.16f));
            cw_cur = make_mix_float(
                g, make_math_scale(g, g_pol, 0.85f), cw_cur,
                make_map_range(g, g_pol, 0.0f, 1.0f, 0.85f, 0.96f));
            // Localized rub-through on sharpest pinch crest (pale frosted worn clay-ochre peek!)
            col = make_mix_color_const_b(
                g, make_math_scale(g, g_rub, 0.68f), col, {0.71f, 0.54f, 0.28f});
            body_rough = make_clamp01(
                g, make_math_binary(g, node_type::add_float, body_rough, make_math_scale(g, g_rub, 0.45f)));
            cw_cur = make_math_binary(
                g, node_type::multiply_float, cw_cur, make_map_range(g, g_rub, 0.0f, 1.0f, 1.0f, 0.14f));
        }

        // Localized crevice/trough coastal silt deposition (suppressed by grip contact & stream center!)
        if (wear_s && p.weather_deposit_strength > 1.0e-4f) {
            auto dep_w = wear_s->b;
            if (p.weather_grip_strength > 1.0e-4f) {
                dep_w = make_math_binary(
                    g, node_type::multiply_float, dep_w,
                    make_map_range(g, make_math_scale(g, wear_s->r, p.weather_grip_strength),
                                   0.0f, 1.0f, 1.0f, 0.12f));
            }
            if (env_s && p.weather_runoff_strength > 1.0e-4f) {
                dep_w = make_math_binary(
                    g, node_type::multiply_float, dep_w,
                    make_map_range(g, make_math_scale(g, env_s->g, p.weather_runoff_strength),
                                   0.0f, 1.0f, 1.0f, 0.22f));
            }
            const auto dep_m = make_clamp01(
                g, make_math_scale(
                       g, make_math_binary(
                              g, node_type::multiply_float, dep_w,
                              make_map_range(g, fine_break, 0.22f, 0.78f, 0.50f, 1.15f)),
                       p.weather_deposit_strength));
            // Warm coastal grey-brown ash/silt (visually distinct from glassy dark amber pooling!)
            col = make_mix_color_const_b(
                g, make_math_scale(g, dep_m, 0.80f), col, {0.21f, 0.165f, 0.105f});
            body_rough = make_clamp01(
                g, make_math_binary(g, node_type::add_float, body_rough, make_math_scale(g, dep_m, 0.58f)));
            coat_rough = make_clamp01(
                g, make_math_binary(g, node_type::add_float, coat_rough, make_math_scale(g, dep_m, 0.42f)));
            cw_cur = make_math_binary(
                g, node_type::multiply_float, cw_cur, make_map_range(g, dep_m, 0.0f, 1.0f, 1.0f, 0.04f));
            h_body = make_math_binary(
                g, node_type::add_float, h_body,
                make_math_scale(g, make_math_binary(g, node_type::multiply_float, dep_m, micro_haze), 0.42f));
        }

        coat_weight_dyn = make_clamp01(g, cw_cur);
    }

    const auto body_normal = make_bump(
        g, h_body, std::clamp(p.brush_bump_strength, 0.08f, 0.26f),
        std::max(p.brush_bump_distance, 0.0014f));
    const auto coat_normal = make_bump(g, h_coat, 0.085f, 0.0012f);

    // 9. Principled BSDF (SubsurfaceWeight = 0.0 since PhaseTree uses primary accel, not triangle subsurface_accel)
    const auto bsdf = g.add_node(node_type::principled_bsdf, "GlazePrincipled");
    check(g.connect(col, bsdf, "BaseColor") &&
              g.set_input(bsdf, "Metallic", SocketValue::floating(p.metallic)) &&
              g.connect(body_rough, bsdf, "Roughness") &&
              g.set_input(bsdf, "DiffuseRoughness", SocketValue::floating(0.35f)) &&
              g.set_input(bsdf, "SubsurfaceWeight", SocketValue::floating(0.0f)) &&
              g.set_input(bsdf, "IOR", SocketValue::floating(p.ior)) &&
              g.set_input(bsdf, "SpecularIORLevel", SocketValue::floating(p.specular_ior_level)) &&
              (coat_weight_dyn
                   ? g.connect(*coat_weight_dyn, bsdf, "CoatWeight")
                   : g.set_input(bsdf, "CoatWeight", SocketValue::floating(std::clamp(p.coat_weight, 0.0f, 1.0f)))) &&
              g.connect(coat_rough, bsdf, "CoatRoughness") &&
              g.set_input(bsdf, "CoatIOR", SocketValue::floating(p.coat_ior)) &&
              g.set_input(bsdf, "CoatTint", SocketValue::color({1.0f, 0.93f, 0.76f})) &&
              g.connect(body_normal, bsdf, "Normal") &&
              g.connect(coat_normal, bsdf, "CoatNormal"),
          "glaze_principled");

    g.set_root(ShaderDomain::surface, OutputRef{bsdf, "Closure"});
    return g;
}

// High-craft raw porous stoneware bisque clay (exposed chips & unglazed pottery)
[[nodiscard]] ShaderGraph build_stoneware_bisque_graph(const CeramicMaterialParams &p) {
    ShaderGraph g;

    const auto obj_attr = g.add_node(node_type::attribute, "HFObjectP");
    check(g.set_property(obj_attr, "Attribute", SocketValue::string("hf:object_p")), "bisque_obj_p");
    const OutputRef obj_p{obj_attr, "Vector"};

    const auto prox_attr = g.add_node(node_type::attribute, "HFPhaseProx");
    check(g.set_property(prox_attr, "Attribute", SocketValue::string("hf:phase_proximity")), "bisque_prox");
    const OutputRef prox{prox_attr, "Fac"};

    // Multi-scale warm creamy biscuit mottling + tactile sandy stoneware grog grain (ZERO Voronoi grid!)
    const auto broad_clay = make_noise(g, obj_p, 16.0f, 4.0f, 0.60f, 0.16f);
    const auto med_clay = make_noise(g, obj_p, 64.0f, 5.0f, 0.68f);
    const auto sandy_grain = make_noise(g, obj_p, std::max(p.grain_scale, 130.0f), 6.0f, 0.76f);
    auto col = make_mix_color_const_b(
        g, make_map_range(g, broad_clay, 0.25f, 0.78f, 0.0f, 0.62f),
        make_const_color(g, p.base_color), p.secondary_color);
    // Warm sandy grog micro-variation so the exposed clay reads visibly grainy like N1.png
    const Vec3f sand_dark{
        p.secondary_color.x * 0.78f,
        p.secondary_color.y * 0.74f,
        p.secondary_color.z * 0.68f};
    col = make_mix_color_const_b(
        g, make_map_range(g, sandy_grain, 0.22f, 0.62f, 0.32f, 0.0f), col, sand_dark);

    // Dual-scale dark iron-oxide sesame stoneware speckles (bold medium + crisp fine flecks)
    const auto grog_v1 = make_voronoi(g, obj_p, std::max(p.speckle_scale, 52.0f), "F1", 0.96f);
    const auto grog_m1 = make_map_range(
        g, grog_v1, 0.0f, 0.165f, std::clamp(p.speckle_strength * 1.35f, 0.0f, 0.82f), 0.0f);
    const auto grog_v2 = make_voronoi(g, obj_p, std::max(p.speckle_scale * 1.9f, 105.0f), "F1", 0.97f);
    const auto grog_m2 = make_map_range(
        g, grog_v2, 0.0f, 0.145f, std::clamp(p.speckle_strength * 0.95f, 0.0f, 0.65f), 0.0f);
    const auto grog_mask = make_math_binary(g, node_type::maximum_float, grog_m1, grog_m2);
    col = make_mix_color_const_b(g, grog_mask, col, {0.11f, 0.062f, 0.026f});

    // Subtle warm kiln-toasted stain immediately adjacent to stepped glaze cliff via `hf:phase_proximity`
    const auto rim_stain = make_map_range(
        g, prox, 0.0f, std::max(p.edge_patina_width, 0.007f),
        std::clamp(p.edge_patina_strength, 0.0f, 0.50f), 0.0f);
    col = make_mix_color_const_b(g, rim_stain, col, p.edge_patina_color);

    // Tactile chalky-sandy stoneware bisque bump: hand-pressed unevenness + crisp sand grit + grog pits
    auto h_bisque = make_math_binary(
        g, node_type::subtract_float,
        make_math_binary(g, node_type::add_float,
                         make_math_scale(g, med_clay, 0.45f),
                         make_math_scale(g, sandy_grain, 0.72f)),
        make_math_scale(g, grog_mask, 0.45f));

    auto rough = make_map_range(
        g, sandy_grain, 0.0f, 1.0f,
        std::clamp(p.roughness - 0.02f, 0.92f, 0.98f),
        std::clamp(p.roughness + 0.02f, 0.95f, 0.995f));

    // Experiment 04D on exposed stoneware bisque:
    //   D2: boundary grog grit & patchy residual thin-glaze wisps right at the fracture foot
    //   D3/D5: localized concave/foot dust deposition & coastal exposure weathering
    std::optional<OutputRef> bisque_coat_w;
    const bool has_04d_bisque =
        p.fracture_attr_map_image_id != 0u &&
        (p.fracture_clay_boundary_grit > 1.0e-4f ||
         p.fracture_residual_thin_glaze > 1.0e-4f ||
         p.fracture_deposition > 1.0e-4f ||
         p.fracture_exposure > 1.0e-4f);
    if (has_04d_bisque) {
        const auto sep_bp = g.add_node(node_type::separate_xyz, "BisqueObjPXYZ");
        check(g.connect({obj_attr, "Color"}, sep_bp, "Vector"), "bisque_sep_xyz");
        const auto y_gate = make_map_range(
            g, {sep_bp, "Y"}, p.crown_map_y_min, p.crown_map_y_min + 0.025f, 0.0f, 1.0f);
        const auto cuv = build_crown_map_uv(g, obj_p, p);
        const auto am = sample_craft_data_map(
            g, cuv, p.fracture_attr_map_image_id, "FractureAttrBisqueTex");
        const auto in_roi = make_math_binary(
            g, node_type::multiply_float,
            make_map_range(g, am.a, 0.12f, 0.38f, 0.0f, 1.0f), y_gate);

        // d_2d <= 0 on exposed clay; foot_band hugs [-7.5 mm .. 0 mm] immediately outside glaze wall
        const auto d2d_m = make_map_range(g, am.r, 0.0f, 1.0f, -0.012f, 0.012f, false, "LINEAR");
        const auto foot_band = make_math_binary(
            g, node_type::multiply_float,
            make_map_range(g, d2d_m, -0.0078f, -0.0002f, 0.0f, 1.0f), in_roi);
        const auto concave_clay = make_math_binary(
            g, node_type::multiply_float,
            make_map_range(g, am.g, 0.18f, 0.47f, 1.0f, 0.0f), foot_band);

        // D2a: Crisp fractured clay rim stoneware grog contrast & sharper micro-relief
        if (p.fracture_clay_boundary_grit > 1.0e-4f) {
            const auto rim_grit_n = make_noise(g, obj_p, 260.0f, 5.0f, 0.78f);
            const auto rim_grit_w = make_math_scale(
                g, make_math_binary(g, node_type::multiply_float, foot_band,
                                    make_map_range(g, rim_grit_n, 0.25f, 0.72f, 1.0f, 0.0f)),
                std::clamp(p.fracture_clay_boundary_grit * 0.48f, 0.0f, 0.55f));
            col = make_mix_color_const_b(g, rim_grit_w, col, {0.20f, 0.145f, 0.095f});
            h_bisque = make_math_binary(
                g, node_type::add_float, h_bisque,
                make_math_scale(
                    g, make_math_binary(g, node_type::multiply_float, foot_band, rim_grit_n),
                    std::clamp(p.fracture_clay_boundary_grit * 0.45f, 0.0f, 0.55f)));
        }

        // D2b: Patchy fused residual thin-glaze wisps clinging unevenly right at the cliff foot
        if (p.fracture_residual_thin_glaze > 1.0e-4f) {
            const auto wisp_n = make_noise(g, obj_p, 68.0f, 4.0f, 0.62f, 0.25f);
            const auto narrow_foot = make_math_binary(
                g, node_type::multiply_float,
                make_map_range(g, d2d_m, -0.0052f, -0.0002f, 0.0f, 1.0f), in_roi);
            const auto wisp_m = make_math_scale(
                g, make_math_binary(
                       g, node_type::multiply_float, narrow_foot,
                       make_map_range(g, wisp_n, 0.46f, 0.74f, 0.0f, 1.0f)),
                std::clamp(p.fracture_residual_thin_glaze, 0.0f, 1.0f));
            col = make_mix_color_const_b(g, make_math_scale(g, wisp_m, 0.68f), col, {0.48f, 0.29f, 0.075f});
            rough = make_mix_float(
                g, wisp_m, rough,
                make_map_range(g, wisp_n, 0.45f, 0.85f, 0.62f, 0.44f));
            bisque_coat_w = make_math_scale(g, wisp_m, 0.30f);
        }

        // D3: Localized concave-pocket & cliff-foot coastal silt deposition on clay
        if (p.fracture_deposition > 1.0e-4f) {
            const auto pocket = make_clamp01(
                g, make_math_binary(
                       g, node_type::add_float,
                       make_math_scale(g, concave_clay, 0.95f),
                       make_math_scale(g, foot_band, 0.42f)));
            const auto clay_dep = make_math_scale(
                g, make_math_binary(
                       g, node_type::multiply_float, pocket,
                       make_math_add_const(g, make_math_scale(g, broad_clay, 0.55f), 0.45f)),
                std::clamp(p.fracture_deposition * 0.75f, 0.0f, 0.85f));
            col = make_mix_color_const_b(g, clay_dep, col, {0.21f, 0.165f, 0.118f});
        }

        // D5: Environmental exposure patina across open exposed bisque (clean pale in Fresh, weathered in Aged)
        if (p.fracture_exposure > 1.0e-4f) {
            const auto exp_m = make_math_scale(
                g, make_math_binary(
                       g, node_type::multiply_float, in_roi,
                       make_math_add_const(g, make_math_scale(g, broad_clay, 0.60f), 0.40f)),
                std::clamp(p.fracture_exposure * 0.34f, 0.0f, 0.45f));
            col = make_mix_color_const_b(g, exp_m, col, {0.35f, 0.285f, 0.205f});
        }
    }

    // Experiment 05: Full-hat continuous 3D Weathering on Exposed Stoneware Bisque
    // Eliminates the y > 0.32 m seam; porous clay wicks rain stains 2x wider than glaze;
    // fresh_damage (env.A) protects recent chips so two time layers read crisply!
    const bool has_05_bisque =
        (p.weather_env_map_image_id != 0u || p.weather_wear_map_image_id != 0u) &&
        (p.weather_exposure_strength > 1.0e-4f || p.weather_runoff_strength > 1.0e-4f ||
         p.weather_deposit_strength > 1.0e-4f || p.weather_grip_strength > 1.0e-4f);
    if (has_05_bisque) {
        const auto sep_w = g.add_node(node_type::separate_xyz, "BisqueWeatherXYZ");
        check(g.connect({obj_attr, "Color"}, sep_w, "Vector"), "bisque_weather_xyz");
        const auto w_uv = build_hat_meridian_disk_uv(
            g, {sep_w, "X"}, {sep_w, "Y"}, {sep_w, "Z"}, p.weather_map_r_max_m);
        const auto stain_n = make_noise(g, obj_p, 28.0f, 4.0f, 0.62f, 0.22f);

        std::optional<SampledDataRgba> env_s;
        std::optional<SampledDataRgba> wear_s;
        if (p.weather_env_map_image_id != 0u) {
            env_s = sample_craft_data_map(g, w_uv, p.weather_env_map_image_id, "WeatherEnvBisque");
        }
        if (p.weather_wear_map_image_id != 0u) {
            wear_s = sample_craft_data_map(g, w_uv, p.weather_wear_map_image_id, "WeatherWearBisque");
        }

        // Two-time-layer gate: old_clay_gate = 1 on old exposed clay, -> 0.08 on fresh recent chips!
        OutputRef old_gate = env_s
            ? make_map_range(g, env_s->a, 0.0f, 1.0f, 1.0f, 0.06f)
            : make_map_range(g, broad_clay, 0.0f, 1.0f, 1.0f, 1.0f, true, "LINEAR");

        // Full-hat aged stoneware exposure patina (uniformly continuous across crown, cylinder & brim!)
        if (env_s && p.weather_exposure_strength > 1.0e-4f) {
            const auto aged_base = make_math_add_const(g, make_math_scale(g, env_s->r, 0.55f), 0.45f);
            const auto aged_w = make_clamp01(
                g, make_math_scale(
                       g, make_math_binary(
                              g, node_type::multiply_float,
                              make_math_binary(g, node_type::multiply_float, aged_base, old_gate),
                              make_map_range(g, stain_n, 0.20f, 0.80f, 0.55f, 1.15f)),
                       p.weather_exposure_strength * 0.44f));
            col = make_mix_color_const_b(g, aged_w, col, {0.36f, 0.285f, 0.195f});
        }

        // Porous clay capillary rain-runoff wicking: absorbs BOTH center & rim broadly into rich umber-ochre!
        if (env_s && p.weather_runoff_strength > 1.0e-4f) {
            const auto wick_raw = make_clamp01(
                g, make_math_binary(
                       g, node_type::add_float,
                       make_math_scale(g, env_s->g, 0.92f),
                       make_math_scale(g, env_s->b, 0.85f)));
            const auto wick_m = make_clamp01(
                g, make_math_scale(
                       g, make_math_binary(
                              g, node_type::multiply_float,
                              make_math_binary(g, node_type::multiply_float, wick_raw, old_gate),
                              make_map_range(g, stain_n, 0.18f, 0.82f, 0.58f, 1.18f)),
                       p.weather_runoff_strength * 0.72f));
            col = make_mix_color_const_b(g, wick_m, col, {0.22f, 0.145f, 0.068f});
        }

        // Crevice/trough coastal silt & grip finger-oil absorption on exposed clay
        if (wear_s && p.weather_deposit_strength > 1.0e-4f) {
            const auto c_dep = make_clamp01(
                g, make_math_scale(
                       g, make_math_binary(g, node_type::multiply_float, wear_s->b, old_gate),
                       p.weather_deposit_strength * 0.70f));
            col = make_mix_color_const_b(g, c_dep, col, {0.18f, 0.138f, 0.092f});
        }

        // Fresh recent impact chips stay crisp, pale, clean raw bisque (high contrast vs aged clay!)
        if (env_s) {
            const auto fresh_w = make_map_range(g, env_s->a, 0.25f, 0.85f, 0.0f, 0.52f);
            col = make_mix_color_const_b(g, fresh_w, col, {0.88f, 0.79f, 0.65f});
        }
    }

    const auto bisque_normal = make_bump(
        g, h_bisque, std::clamp(p.grain_bump_strength * 1.35f, 0.26f, 0.52f),
        std::max(p.grain_bump_distance, 0.0026f));

    // Pure ultra-matte chalky Oren-Nayar stoneware bisque (ZERO Sheen; optional micro residual thin-glaze coat at foot!)
    const auto bsdf = g.add_node(node_type::principled_bsdf, "BisquePrincipled");
    check(g.connect(col, bsdf, "BaseColor") &&
              g.set_input(bsdf, "Metallic", SocketValue::floating(0.0f)) &&
              g.connect(rough, bsdf, "Roughness") &&
              g.set_input(bsdf, "DiffuseRoughness", SocketValue::floating(1.0f)) &&
              g.set_input(bsdf, "SubsurfaceWeight", SocketValue::floating(0.0f)) &&
              g.set_input(bsdf, "IOR", SocketValue::floating(p.ior)) &&
              g.set_input(bsdf, "SpecularIORLevel", SocketValue::floating(std::clamp(p.specular_ior_level, 0.02f, 0.06f))) &&
              (bisque_coat_w
                   ? g.connect(*bisque_coat_w, bsdf, "CoatWeight")
                   : g.set_input(bsdf, "CoatWeight", SocketValue::floating(0.0f))) &&
              g.set_input(bsdf, "CoatRoughness", SocketValue::floating(0.28f)) &&
              g.set_input(bsdf, "CoatIOR", SocketValue::floating(1.54f)) &&
              g.set_input(bsdf, "SheenWeight", SocketValue::floating(0.0f)) &&
              g.connect(bisque_normal, bsdf, "Normal"),
          "bisque_principled");

    g.set_root(ShaderDomain::surface, OutputRef{bsdf, "Closure"});
    return g;
}

// Experiment 05 E2: Hand-brushed ochre oil/lacquer repair paint applied over weathered ceramic.
// Features directional impasto brush ridges, satin-matte oxidized sheen (distinct from glossy glaze),
// second-season rub scratches, and a rotation-invariant pale dried-primer backface on curled flaps!
[[nodiscard]] ShaderGraph build_repair_paint_graph(const CeramicMaterialParams &p) {
    ShaderGraph g;

    const auto obj_attr = g.add_node(node_type::attribute, "HFObjectP");
    check(g.set_property(obj_attr, "Attribute", SocketValue::string("hf:object_p")), "paint_obj_p");
    const OutputRef obj_p{obj_attr, "Vector"};

    // Rotation-invariant curled-underside detection in Psycles Z-up world space:
    // dot(GeometricNormal, normalize((P.x, P.y, max(P.z - 0.22, 0)))) < 0 on curled backface!
    const auto geom = g.add_node(node_type::geometry, "PaintGeom");
    const auto p2v = g.add_node(node_type::point_to_vector, "PaintP2V");
    check(g.connect({geom, "Position"}, p2v, "Point"), "paint_p2v");
    auto dot_axis = [&](Vec3f axis, const char *lbl) -> OutputRef {
        const auto dn = g.add_node(node_type::vector_math, lbl);
        check(g.set_property(dn, "Operation", SocketValue::string("DOT_PRODUCT")) &&
                  g.connect({p2v, "Vector"}, dn, "A") &&
                  g.set_input(dn, "B", SocketValue::vector(axis)),
              lbl);
        return {dn, "Value"};
    };
    const auto wp_x = dot_axis({1.0f, 0.0f, 0.0f}, "PaintWPX");
    const auto wp_y = dot_axis({0.0f, 1.0f, 0.0f}, "PaintWPY");
    const auto wp_z = dot_axis({0.0f, 0.0f, 1.0f}, "PaintWPZ");
    const auto zp_off = make_map_range(g, wp_z, 0.22f, 0.62f, 0.0f, 0.40f, true, "LINEAR");
    const auto rad_comb = g.add_node(node_type::combine_xyz, "PaintRadVec");
    check(g.connect(wp_x, rad_comb, "X") &&
              g.connect(wp_y, rad_comb, "Y") &&
              g.connect(zp_off, rad_comb, "Z"),
          "paint_rad_vec");
    const auto rad_norm = g.add_node(node_type::vector_math, "PaintRadNorm");
    check(g.set_property(rad_norm, "Operation", SocketValue::string("NORMALIZE")) &&
              g.connect({rad_comb, "Vector"}, rad_norm, "A"),
          "paint_rad_norm");
    const auto n2v = g.add_node(node_type::normal_to_vector, "PaintN2V");
    const auto dot_out = g.add_node(node_type::vector_math, "PaintOutDot");
    check(g.connect({geom, "GeometricNormal"}, n2v, "Normal") &&
              g.set_property(dot_out, "Operation", SocketValue::string("DOT_PRODUCT")) &&
              g.connect({n2v, "Vector"}, dot_out, "A") &&
              g.connect({rad_norm, "Vector"}, dot_out, "B"),
          "paint_out_dot");
    // underside_mask = 1 on inward-facing curled paint underside, 0 on outer painted face
    const auto underside_m = make_map_range(g, {dot_out, "Value"}, 0.12f, -0.25f, 0.0f, 1.0f);

    // Anisotropic diagonal brushstroke field (~26 deg upward-right hand sweep)
    const auto brush_map = g.add_node(node_type::mapping, "PaintBrushMap");
    check(g.connect(obj_p, brush_map, "Vector") &&
              g.set_input(brush_map, "Rotation", SocketValue::vector({0.0f, 0.0f, -0.45f})) &&
              g.set_input(brush_map, "Scale", SocketValue::vector({0.28f, 3.6f, 0.45f})),
          "paint_brush_map");
    const auto brush_streak = make_noise(g, {brush_map, "Vector"}, 36.0f, 4.0f, 0.58f, 0.12f);
    const auto brush_fine = make_noise(g, {brush_map, "Vector"}, 115.0f, 3.0f, 0.65f);
    const auto paint_age_n = make_noise(g, obj_p, 22.0f, 4.0f, 0.60f, 0.18f);

    // Distinct hand-mixed repair ochre-mustard pigment with brushstroke thickness variation
    auto col = make_mix_color_const_b(
        g, make_map_range(g, brush_streak, 0.25f, 0.78f, 0.0f, 0.55f),
        make_const_color(g, p.base_color), p.secondary_color);

    // Second-season rub scratches & light top wear (newer, lighter than E1 decades-old weathering!)
    const auto scratch_map = g.add_node(node_type::mapping, "PaintScratchMap");
    check(g.connect(obj_p, scratch_map, "Vector") &&
              g.set_input(scratch_map, "Rotation", SocketValue::vector({0.0f, 0.0f, 0.32f})) &&
              g.set_input(scratch_map, "Scale", SocketValue::vector({0.35f, 4.2f, 0.55f})),
          "paint_scratch_map");
    const auto scratch_n = make_noise(g, {scratch_map, "Vector"}, 58.0f, 3.0f, 0.62f);
    const auto scratch_m = make_math_scale(
        g, make_map_range(g, scratch_n, 0.68f, 0.86f, 0.0f, 1.0f),
        std::clamp(p.paint_scratch_strength, 0.0f, 1.0f));
    col = make_mix_color_const_b(g, make_math_scale(g, scratch_m, 0.52f), col, p.paint_underside_color);

    // Light second-season soot along curling/free edges via phase_proximity
    const auto prox_attr = g.add_node(node_type::attribute, "HFPhaseProx");
    check(g.set_property(prox_attr, "Attribute", SocketValue::string("hf:phase_proximity")), "paint_prox");
    const auto edge_grime = make_math_scale(
        g, make_map_range(g, {prox_attr, "Fac"}, 0.0002f, 0.0045f, 1.0f, 0.0f),
        std::clamp(p.paint_edge_wear * 0.45f, 0.0f, 0.55f));
    col = make_mix_color_const_b(g, edge_grime, col, {0.16f, 0.11f, 0.048f});

    // Pale chalky oxidized primer/pigment back on curled underside!
    col = make_mix_color_const_b(g, underside_m, col, p.paint_underside_color);

    // Satin-matte oil paint roughness (distinct from ceramic clearcoat!) -> chalky matte on underside
    auto rough = make_map_range(
        g, make_math_binary(g, node_type::add_float,
                            make_math_scale(g, paint_age_n, 0.65f),
                            make_math_scale(g, scratch_m, 0.55f)),
        0.0f, 1.0f, std::clamp(p.roughness - 0.08f, 0.26f, 0.72f),
        std::clamp(p.roughness + 0.16f, 0.42f, 0.88f));
    rough = make_mix_float(
        g, underside_m, rough,
        make_map_range(g, underside_m, 0.0f, 1.0f, 0.86f, 0.90f));
    const auto coat_w = make_map_range(
        g, underside_m, 0.0f, 1.0f, std::clamp(p.coat_weight, 0.0f, 0.35f), 0.0f);

    // Impasto brush-ridge bump on outer face, finer chalky grain on curled underside
    const auto h_top = make_math_binary(
        g, node_type::add_float,
        make_math_scale(g, brush_streak, 0.62f),
        make_math_binary(g, node_type::subtract_float,
                         make_math_scale(g, brush_fine, 0.38f),
                         make_math_scale(g, scratch_m, 0.45f)));
    const auto h_paint = make_mix_float(g, underside_m, h_top, make_math_scale(g, paint_age_n, 0.35f));
    const auto paint_normal = make_bump(
        g, h_paint, std::clamp(p.paint_brush_strength, 0.10f, 0.45f), 0.0018f);

    const auto bsdf = g.add_node(node_type::principled_bsdf, "RepairPaintPrincipled");
    check(g.connect(col, bsdf, "BaseColor") &&
              g.set_input(bsdf, "Metallic", SocketValue::floating(0.0f)) &&
              g.connect(rough, bsdf, "Roughness") &&
              g.set_input(bsdf, "DiffuseRoughness", SocketValue::floating(0.65f)) &&
              g.set_input(bsdf, "SubsurfaceWeight", SocketValue::floating(0.0f)) &&
              g.set_input(bsdf, "IOR", SocketValue::floating(1.48f)) &&
              g.set_input(bsdf, "SpecularIORLevel", SocketValue::floating(0.32f)) &&
              g.connect(coat_w, bsdf, "CoatWeight") &&
              g.set_input(bsdf, "CoatRoughness", SocketValue::floating(std::clamp(p.coat_roughness, 0.18f, 0.48f))) &&
              g.set_input(bsdf, "CoatIOR", SocketValue::floating(1.48f)) &&
              g.connect(paint_normal, bsdf, "Normal"),
          "repair_paint_bsdf");

    g.set_root(ShaderDomain::surface, OutputRef{bsdf, "Closure"});
    return g;
}

} // namespace

ShaderGraph build_ceramic_material_graph(const CeramicMaterialParams &params) {
    if (params.archetype == "MAT_REPAIR_PAINT") {
        return build_repair_paint_graph(params);
    }
    if (params.archetype == "MAT_CRACKLED_GLAZE" || params.coat_weight > 0.25f) {
        return build_crackled_glaze_graph(params);
    }
    if (params.archetype == "MAT_STUDIO_SWEEP") {
        return build_studio_backdrop_graph(params);
    }
    if (params.archetype == "MAT_GREY_CLAY") {
        return build_grey_clay_graph(params);
    }
    if (params.archetype == "MAT_HAMMERED_BRONZE" || params.metallic > 0.5f) {
        ShaderGraph g;
        const auto obj_attr = g.add_node(node_type::attribute, "HFObjectP");
        check(g.set_property(obj_attr, "Attribute", SocketValue::string("hf:object_p")), "bronze_obj");
        const auto dimples = make_voronoi(g, {obj_attr, "Vector"}, 26.0f, "F1", 0.85f);
        const auto normal = make_bump(g, dimples, 0.18f, 0.002f);
        const auto bsdf = g.add_node(node_type::principled_bsdf, "BronzePrincipled");
        check(g.set_input(bsdf, "BaseColor", SocketValue::color(params.base_color)) &&
                  g.set_input(bsdf, "Metallic", SocketValue::floating(params.metallic)) &&
                  g.set_input(bsdf, "Roughness", SocketValue::floating(params.roughness)) &&
                  g.connect(normal, bsdf, "Normal"),
              "bronze_bsdf");
        g.set_root(ShaderDomain::surface, OutputRef{bsdf, "Closure"});
        return g;
    }
    return build_stoneware_bisque_graph(params);
}

ShaderGraph build_grey_clay_graph(const CeramicMaterialParams &params) {
    ShaderGraph g;
    const auto bsdf = g.add_node(node_type::principled_bsdf, "GreyClayPrincipled");
    check(g.set_input(bsdf, "BaseColor", SocketValue::color(params.base_color)) &&
              g.set_input(bsdf, "Metallic", SocketValue::floating(0.0f)) &&
              g.set_input(bsdf, "Roughness", SocketValue::floating(params.roughness)) &&
              g.set_input(bsdf, "DiffuseRoughness", SocketValue::floating(0.60f)) &&
              g.set_input(bsdf, "SpecularIORLevel", SocketValue::floating(params.specular_ior_level)) &&
              g.set_input(bsdf, "CoatWeight", SocketValue::floating(0.0f)),
          "grey_clay_bsdf");
    g.set_root(ShaderDomain::surface, OutputRef{bsdf, "Closure"});
    return g;
}

ShaderGraph build_studio_backdrop_graph(const CeramicMaterialParams &params) {
    ShaderGraph g;
    const auto bsdf = g.add_node(node_type::principled_bsdf, "StudioSweepPrincipled");
    check(g.set_input(bsdf, "BaseColor", SocketValue::color(params.base_color)) &&
              g.set_input(bsdf, "Metallic", SocketValue::floating(0.0f)) &&
              g.set_input(bsdf, "Roughness", SocketValue::floating(params.roughness)) &&
              g.set_input(bsdf, "DiffuseRoughness", SocketValue::floating(0.65f)) &&
              g.set_input(bsdf, "SpecularIORLevel", SocketValue::floating(params.specular_ior_level)) &&
              g.set_input(bsdf, "CoatWeight", SocketValue::floating(0.0f)),
          "studio_sweep_bsdf");
    g.set_root(ShaderDomain::surface, OutputRef{bsdf, "Closure"});
    return g;
}

ShaderGraph build_phase_diagnostic_graph(bool is_phasetree) {
    ShaderGraph g;
    const auto em = g.add_node(node_type::emission, "PhaseDiagOut");
    if (!is_phasetree) {
        check(g.set_input(em, "Color", SocketValue::color({-1.0f, 1.0f, -1.0f})) &&
                  g.set_input(em, "Strength", SocketValue::floating(1.0f)),
              "phase_diag_bg");
        g.set_root(ShaderDomain::surface, OutputRef{em, "Closure"});
        return g;
    }
    const auto attr_ph = g.add_node(node_type::attribute, "PhaseId");
    const auto attr_prox = g.add_node(node_type::attribute, "PhaseProx");
    const auto attr_in = g.add_node(node_type::attribute, "InnerPhase");
    const auto comb = g.add_node(node_type::combine_color, "PackPhase");
    check(g.set_property(attr_ph, "Attribute", SocketValue::string("hf:phase_id")) &&
              g.set_property(attr_prox, "Attribute", SocketValue::string("hf:phase_proximity")) &&
              g.set_property(attr_in, "Attribute", SocketValue::string("hf:inner_phase_id")) &&
              g.connect({attr_ph, "Fac"}, comb, "R") &&
              g.connect({attr_prox, "Fac"}, comb, "G") &&
              g.connect({attr_in, "Fac"}, comb, "B") &&
              g.connect({comb, "Color"}, em, "Color") &&
              g.set_input(em, "Strength", SocketValue::floating(1.0f)),
          "phase_diag_pt");
    g.set_root(ShaderDomain::surface, OutputRef{em, "Closure"});
    return g;
}

ShaderGraph build_sculpt_diagnostic_graph(bool is_phasetree) {
    ShaderGraph g;
    const auto em = g.add_node(node_type::emission, "SculptDiagOut");
    if (!is_phasetree) {
        check(g.set_input(em, "Color", SocketValue::color({-1.0f, -1.0f, -1.0f})) &&
                  g.set_input(em, "Strength", SocketValue::floating(1.0f)),
              "sculpt_diag_bg");
        g.set_root(ShaderDomain::surface, OutputRef{em, "Closure"});
        return g;
    }
    const auto attr_depth = g.add_node(node_type::attribute, "SculptDepth");
    const auto attr_thick = g.add_node(node_type::attribute, "GlazeThickness");
    const auto attr_ph = g.add_node(node_type::attribute, "PhaseId");
    const auto comb = g.add_node(node_type::combine_color, "PackSculpt");
    check(g.set_property(attr_depth, "Attribute", SocketValue::string("hf:sculpt_depth")) &&
              g.set_property(attr_thick, "Attribute", SocketValue::string("hf:glaze_thickness")) &&
              g.set_property(attr_ph, "Attribute", SocketValue::string("hf:phase_id")) &&
              g.connect({attr_depth, "Fac"}, comb, "R") &&
              g.connect({attr_thick, "Fac"}, comb, "G") &&
              g.connect({attr_ph, "Fac"}, comb, "B") &&
              g.connect({comb, "Color"}, em, "Color") &&
              g.set_input(em, "Strength", SocketValue::floating(1.0f)),
          "sculpt_diag_pt");
    g.set_root(ShaderDomain::surface, OutputRef{em, "Closure"});
    return g;
}

ShaderGraph build_groove_diagnostic_graph(bool is_phasetree, float groove_ref_m) {
    ShaderGraph g;
    const auto em = g.add_node(node_type::emission, "GrooveDiagOut");
    if (!is_phasetree) {
        check(g.set_input(em, "Color", SocketValue::color({-1.0f, -1.0f, -1.0f})) &&
                  g.set_input(em, "Strength", SocketValue::floating(1.0f)),
              "groove_diag_bg");
        g.set_root(ShaderDomain::surface, OutputRef{em, "Closure"});
        return g;
    }
    const auto attr_gd = g.add_node(node_type::attribute, "GrooveDepth");
    const auto attr_ph = g.add_node(node_type::attribute, "PhaseId");
    check(g.set_property(attr_gd, "Attribute", SocketValue::string("hf:groove_depth")) &&
              g.set_property(attr_ph, "Attribute", SocketValue::string("hf:phase_id")),
          "groove_diag_attrs");
    const float ref_safe = groove_ref_m > 1.0e-6f ? groove_ref_m : 0.003f;
    const auto w_clamped = make_map_range(
        g, {attr_gd, "Fac"}, 0.0f, ref_safe, 0.0f, 1.0f, true, "LINEAR");
    const auto comb = g.add_node(node_type::combine_color, "PackGroove");
    check(g.connect({attr_gd, "Fac"}, comb, "R") &&
              g.connect(w_clamped, comb, "G") &&
              g.connect({attr_ph, "Fac"}, comb, "B") &&
              g.connect({comb, "Color"}, em, "Color") &&
              g.set_input(em, "Strength", SocketValue::floating(1.0f)),
          "groove_diag_pt");
    g.set_root(ShaderDomain::surface, OutputRef{em, "Closure"});
    return g;
}

ShaderGraph build_world_dome_graph(Vec3f color, float strength) {
    ShaderGraph g;
    const auto bg = g.add_node(node_type::background, "StudioDome");
    check(g.set_input(bg, "Color", SocketValue::color(color)) &&
              g.set_input(bg, "Strength", SocketValue::floating(strength)),
          "world_dome");
    g.set_root(ShaderDomain::surface, OutputRef{bg, "Closure"});
    return g;
}

ShaderGraph build_weathering_debug_graph(
    const CeramicMaterialParams &p, const std::string &debug_mode) {
    ShaderGraph g;
    const auto em = g.add_node(node_type::emission, "WeatherDebugOut");
    if (p.archetype == "MAT_STUDIO_SWEEP") {
        check(g.set_input(em, "Color", SocketValue::color({0.04f, 0.04f, 0.045f})) &&
                  g.set_input(em, "Strength", SocketValue::floating(1.0f)),
              "weather_dbg_floor");
        g.set_root(ShaderDomain::surface, OutputRef{em, "Closure"});
        return g;
    }
    const auto obj_attr = g.add_node(node_type::attribute, "HFObjectP");
    check(g.set_property(obj_attr, "Attribute", SocketValue::string("hf:object_p")), "wdbg_obj_p");
    const auto sep_p = g.add_node(node_type::separate_xyz, "WDbgXYZ");
    check(g.connect({obj_attr, "Color"}, sep_p, "Vector"), "wdbg_sep_xyz");
    const auto w_uv = build_hat_meridian_disk_uv(
        g, {sep_p, "X"}, {sep_p, "Y"}, {sep_p, "Z"}, p.weather_map_r_max_m);

    if (debug_mode == "fields_env" && p.weather_env_map_image_id != 0u) {
        const auto s = sample_craft_data_map(g, w_uv, p.weather_env_map_image_id, "WDbgEnv");
        const auto comb = g.add_node(node_type::combine_color, "WDbgEnvComb");
        check(g.connect(s.r, comb, "R") && g.connect(s.g, comb, "G") && g.connect(s.b, comb, "B") &&
                  g.connect({comb, "Color"}, em, "Color") &&
                  g.set_input(em, "Strength", SocketValue::floating(1.0f)),
              "wdbg_env_em");
        g.set_root(ShaderDomain::surface, OutputRef{em, "Closure"});
        return g;
    }
    if (debug_mode == "fields_wear" && p.weather_wear_map_image_id != 0u) {
        const auto s = sample_craft_data_map(g, w_uv, p.weather_wear_map_image_id, "WDbgWear");
        const auto comb = g.add_node(node_type::combine_color, "WDbgWearComb");
        check(g.connect(s.r, comb, "R") && g.connect(s.g, comb, "G") && g.connect(s.b, comb, "B") &&
                  g.connect({comb, "Color"}, em, "Color") &&
                  g.set_input(em, "Strength", SocketValue::floating(1.0f)),
              "wdbg_wear_em");
        g.set_root(ShaderDomain::surface, OutputRef{em, "Closure"});
        return g;
    }
    if (debug_mode == "roughness") {
        // Approximate effective (body_rough, coat_rough, coat_weight) diagnostic pass
        if (p.archetype == "MAT_CRACKLED_GLAZE" && p.weather_env_map_image_id != 0u &&
            p.weather_wear_map_image_id != 0u) {
            const auto se = sample_craft_data_map(g, w_uv, p.weather_env_map_image_id, "WDbgREnv");
            const auto sw = sample_craft_data_map(g, w_uv, p.weather_wear_map_image_id, "WDbgRWear");
            const auto exp_m = make_clamp01(g, make_math_scale(g, se.r, p.weather_exposure_strength));
            const auto dep_m = make_clamp01(g, make_math_scale(g, sw.b, p.weather_deposit_strength));
            const auto rim_m = make_clamp01(g, make_math_scale(g, se.b, p.weather_runoff_strength));
            const auto pol_m = make_clamp01(g, make_math_scale(g, sw.r, p.weather_grip_strength));
            const auto br = make_clamp01(
                g, make_math_add_const(
                       g, make_math_binary(
                              g, node_type::add_float,
                              make_math_scale(g, exp_m, 0.34f),
                              make_math_binary(g, node_type::add_float,
                                               make_math_scale(g, dep_m, 0.50f),
                                               make_math_scale(g, rim_m, 0.38f))),
                       p.roughness));
            const auto cr = make_clamp01(
                g, make_mix_float(
                       g, make_math_scale(g, pol_m, 0.85f),
                       make_math_add_const(g, make_math_scale(g, exp_m, 0.34f), p.coat_roughness),
                       make_map_range(g, pol_m, 0.0f, 1.0f, 0.09f, 0.05f)));
            const auto cw = make_clamp01(
                g, make_math_binary(
                       g, node_type::multiply_float,
                       make_map_range(g, exp_m, 0.0f, 1.0f, p.coat_weight, p.coat_weight * 0.16f),
                       make_map_range(g, dep_m, 0.0f, 1.0f, 1.0f, 0.05f)));
            const auto comb = g.add_node(node_type::combine_color, "WDbgRoughComb");
            check(g.connect(br, comb, "R") && g.connect(cr, comb, "G") && g.connect(cw, comb, "B") &&
                      g.connect({comb, "Color"}, em, "Color") &&
                      g.set_input(em, "Strength", SocketValue::floating(1.0f)),
                  "wdbg_rough_em");
            g.set_root(ShaderDomain::surface, OutputRef{em, "Closure"});
            return g;
        }
        const Vec3f rc{p.roughness, p.coat_roughness, p.coat_weight};
        check(g.set_input(em, "Color", SocketValue::color(rc)) &&
                  g.set_input(em, "Strength", SocketValue::floating(1.0f)),
              "wdbg_rough_const");
        g.set_root(ShaderDomain::surface, OutputRef{em, "Closure"});
        return g;
    }

    check(g.set_input(em, "Color", SocketValue::color(p.base_color)) &&
              g.set_input(em, "Strength", SocketValue::floating(1.0f)),
          "wdbg_fallback");
    g.set_root(ShaderDomain::surface, OutputRef{em, "Closure"});
    return g;
}

} // namespace psycles::apps::hf
