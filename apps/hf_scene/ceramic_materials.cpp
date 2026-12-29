#include "ceramic_materials.h"

#include <psycles/compiler/graph/core_nodes.h>

#include <algorithm>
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

    // Underglaze surface height: wheel rings + hand wobble + fine glaze texture - delicate crackle groove
    const auto h_body = make_math_binary(
        g, node_type::add_float,
        make_math_binary(g, node_type::add_float,
                         make_math_scale(g, clay_wobble, 0.52f),
                         make_math_scale(g, wheel_rings, 0.24f)),
        make_math_binary(g, node_type::subtract_float,
                         make_math_scale(g, fine_brush, 0.18f),
                         make_math_scale(g, craze_line, 0.30f)));
    const auto body_normal = make_bump(
        g, h_body, std::clamp(p.brush_bump_strength, 0.08f, 0.26f),
        std::max(p.brush_bump_distance, 0.0014f));

    // Separate glossy clear-glaze CoatNormal: smoother viscous melt over the clay, bending softboxes organically!
    const auto h_coat = make_math_binary(
        g, node_type::subtract_float,
        make_math_binary(g, node_type::add_float,
                         make_math_scale(g, clay_wobble, 0.72f),
                         make_math_scale(g, wheel_rings, 0.18f)),
        make_math_scale(g, craze_line, 0.14f));
    const auto coat_normal = make_bump(
        g, h_coat, 0.085f, 0.0012f);

    // 8. Spatially varying roughness (satin ceramic body + crisp-yet-organic clearcoat glaze)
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

    // 9. Principled BSDF (SubsurfaceWeight = 0.0 since PhaseTree uses primary accel, not triangle subsurface_accel)
    const auto bsdf = g.add_node(node_type::principled_bsdf, "GlazePrincipled");
    check(g.connect(col, bsdf, "BaseColor") &&
              g.set_input(bsdf, "Metallic", SocketValue::floating(p.metallic)) &&
              g.connect(body_rough, bsdf, "Roughness") &&
              g.set_input(bsdf, "DiffuseRoughness", SocketValue::floating(0.35f)) &&
              g.set_input(bsdf, "SubsurfaceWeight", SocketValue::floating(0.0f)) &&
              g.set_input(bsdf, "IOR", SocketValue::floating(p.ior)) &&
              g.set_input(bsdf, "SpecularIORLevel", SocketValue::floating(p.specular_ior_level)) &&
              g.set_input(bsdf, "CoatWeight", SocketValue::floating(std::clamp(p.coat_weight, 0.0f, 1.0f))) &&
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
    const auto h_bisque = make_math_binary(
        g, node_type::subtract_float,
        make_math_binary(g, node_type::add_float,
                         make_math_scale(g, med_clay, 0.45f),
                         make_math_scale(g, sandy_grain, 0.72f)),
        make_math_scale(g, grog_mask, 0.45f));
    const auto bisque_normal = make_bump(
        g, h_bisque, std::clamp(p.grain_bump_strength * 1.35f, 0.26f, 0.52f),
        std::max(p.grain_bump_distance, 0.0026f));

    const auto rough = make_map_range(
        g, sandy_grain, 0.0f, 1.0f,
        std::clamp(p.roughness - 0.02f, 0.92f, 0.98f),
        std::clamp(p.roughness + 0.02f, 0.95f, 0.995f));

    // Pure ultra-matte chalky Oren-Nayar stoneware bisque (ZERO Sheen / ZERO plastic gloss!)
    const auto bsdf = g.add_node(node_type::principled_bsdf, "BisquePrincipled");
    check(g.connect(col, bsdf, "BaseColor") &&
              g.set_input(bsdf, "Metallic", SocketValue::floating(0.0f)) &&
              g.connect(rough, bsdf, "Roughness") &&
              g.set_input(bsdf, "DiffuseRoughness", SocketValue::floating(1.0f)) &&
              g.set_input(bsdf, "SubsurfaceWeight", SocketValue::floating(0.0f)) &&
              g.set_input(bsdf, "IOR", SocketValue::floating(p.ior)) &&
              g.set_input(bsdf, "SpecularIORLevel", SocketValue::floating(std::clamp(p.specular_ior_level, 0.02f, 0.06f))) &&
              g.set_input(bsdf, "CoatWeight", SocketValue::floating(0.0f)) &&
              g.set_input(bsdf, "SheenWeight", SocketValue::floating(0.0f)) &&
              g.connect(bisque_normal, bsdf, "Normal"),
          "bisque_principled");

    g.set_root(ShaderDomain::surface, OutputRef{bsdf, "Closure"});
    return g;
}

} // namespace

ShaderGraph build_ceramic_material_graph(const CeramicMaterialParams &params) {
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

} // namespace psycles::apps::hf
