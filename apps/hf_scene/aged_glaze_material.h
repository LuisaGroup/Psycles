#pragma once

#include "ceramic_materials.h"

#include <psycles/core/math.h>
#include <psycles/scene/shader_graph.h>

#include <cstdint>
#include <string>

namespace psycles::apps::hf {

// Isolated Experiment 06 ("06-aged-glaze.md") aged-glaze material parameters.
// Keeps Experiment 00-05 `ceramic_materials.h/.cpp` 100% untouched/frozen.
struct AgedGlaze06Params {
    std::string name;
    std::string archetype;
    Vec3f base_color{0.54f, 0.188f, 0.0028f};
    float roughness{0.34f};
    float metallic{0.0f};
    float ior{1.54f};
    float specular_ior_level{0.48f};
    float coat_weight{0.72f};
    float coat_roughness{0.19f};
    float coat_ior{1.55f};
    Vec3f coat_tint{1.0f, 0.90f, 0.68f};

    // Ordered base roughness spread (ZERO legacy 0.22 ceiling!)
    float body_rough_spread{0.045f};
    float coat_rough_lo_mul{0.86f};
    float coat_rough_hi_mul{1.16f};

    // Gentle symmetric kiln thickness & clay-under-glaze macro waviness
    float kiln_mottle_strength{0.12f};
    float macro_body_bump_strength{0.14f};
    float macro_coat_bump_strength{0.065f};
    float macro_bump_distance{0.0014f};

    // 06B Multi-scale surface microstructure (scales in m^-1 for hf:object_p in meters)
    // 1. Under-glaze iron specks (0.1-0.8 mm)
    float iron_scale{360.0f};
    float iron_strength{0.0f};
    float iron_feature_m{0.00055f};
    // 2. Firing bubbles & pinholes (0.2-1.5 mm, partially coupled to deep iron pockets)
    float pinhole_scale{185.0f};
    float pinhole_strength{0.0f};
    float pinhole_bump_strength{0.0f};
    float pinhole_feature_m{0.0010f};
    // 3. Glaze orange-peel viscous undulation (0.5-3 mm, primary softbox specular breaker)
    float peel_scale{420.0f};
    float peel_coat_bump{0.0f};
    float peel_body_bump{0.0f};
    float peel_rough_var{0.0f};
    float peel_feature_m{0.0018f};
    // 4. Clustered weathering pits (1-5 mm, leaving quiet intact glaze zones)
    float pit_scale{155.0f};
    float pit_cluster_scale{28.0f};
    float pit_strength{0.0f};
    float pit_coat_bump{0.0f};
    float pit_rough_boost{0.0f};
    float pit_feature_m{0.0032f};
    // 5. Patchy devitrification / matte fogging (10-60 mm)
    float fog_scale{24.0f};
    float fog_strength{0.0f};

    // Analytical footprint filtering (pixel_rad = 2*tan(vfov/2)/height injected by main.cpp)
    // Preserves average linear BaseColor & folds lost sub-pixel bump variance into roughness.
    float pixel_rad{0.0f};
    float footprint_filter_scale{1.0f};
    float toksvig_peel_rough{0.048f};
    float toksvig_pit_rough{0.036f};
    float toksvig_pin_rough{0.022f};

    // 06C Zoned weathering mask (Non-Color linear RGBA):
    //   R = exposure [0..1], G = grip_polish [0..1], B = groove_depth [0..1], A = leeward_preserve [0..1]
    std::uint64_t zone_map_image_id{0u};
    Vec3f zone_u_bounds{-0.20f, 0.20f, 0.0f}; // x=u_min, y=u_max
    Vec3f zone_v_bounds{-0.16f, 0.16f, 0.0f}; // x=v_min, y=v_max
    float zone_exposure_strength{0.0f};
    float zone_grip_strength{0.0f};
    float zone_groove_strength{0.0f};
    float zone_leeward_strength{0.0f};
    float zone_grip_coat_rough{0.095f};
    float zone_grip_coat_weight{0.88f};
    float zone_groove_y_max{0.056f};
    Vec3f zone_groove_tau_rgb{0.20f, 0.56f, 1.20f};

    // 07 Full-hat non-overlapping history overlay gains (zero duplicate exposure/grip/pooling!)
    float hat07_runoff_strength{0.0f};
    float hat07_deposit_strength{0.0f};
    float hat07_rub_strength{0.0f};

    // Legacy A0 reference inputs (used ONLY for exact A0 BSDF diagnostic readout without editing 05)
    float a0_brush_scale{38.0f};
    float a0_edge_patina_width{0.0075f};
    float a0_edge_patina_strength{0.0f};
};

// Build isolated Experiment 06 (MAT_AGED_GLAZE_06) or Experiment 07 (MAT_GOLDEN_GLAZE_07) BSDF graph.
// MAT_GOLDEN_GLAZE_07 throws if required full-hat weather maps are missing (never falls back to coupon).
[[nodiscard]] scene::ShaderGraph build_aged_glaze_06_graph(
    const AgedGlaze06Params &params, const CeramicMaterialParams *craft = nullptr);

// Exact emission diagnostic pass for BSDF inputs: R=Roughness, G=CoatRoughness, B=CoatWeight.
// Supports MAT_AGED_GLAZE_06, MAT_GOLDEN_GLAZE_07, and legacy A0 MAT_CRACKLED_GLAZE.
[[nodiscard]] scene::ShaderGraph build_aged_glaze_06_bsdf_diag_graph(
    const AgedGlaze06Params &params, bool is_legacy_a0, const CeramicMaterialParams *craft = nullptr);

// Exact emission diagnostic pass for 06C/07 4-zone inputs: R=exposure, G=grip_polish, B=groove_depth.
[[nodiscard]] scene::ShaderGraph build_aged_glaze_06_zones_diag_graph(
    const AgedGlaze06Params &params, const CeramicMaterialParams *craft = nullptr);

} // namespace psycles::apps::hf
