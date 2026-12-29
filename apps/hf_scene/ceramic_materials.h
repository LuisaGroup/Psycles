#pragma once

#include <psycles/core/math.h>
#include <psycles/scene/shader_graph.h>

#include <string>

namespace psycles::apps::hf {

struct CeramicMaterialParams {
    std::string name;
    std::string archetype;
    Vec3f base_color{0.6f, 0.55f, 0.48f};
    Vec3f secondary_color{0.45f, 0.38f, 0.30f};
    Vec3f pooling_color{0.35f, 0.16f, 0.02f};
    Vec3f edge_patina_color{0.18f, 0.09f, 0.03f};
    float roughness{0.55f};
    float metallic{0.0f};
    float ior{1.52f};
    float specular_ior_level{0.45f};
    float coat_weight{0.0f};
    float coat_roughness{0.08f};
    float coat_ior{1.56f};

    // Craft detail knobs (read from Scene IR `craft` block)
    float grain_scale{145.0f};
    float grain_bump_strength{0.18f};
    float grain_bump_distance{0.0022f};
    float speckle_scale{88.0f};
    float speckle_strength{0.22f};
    float crackle_scale{32.0f};
    float crackle_width{0.035f};
    float crackle_darken{0.30f};
    float crackle_bump_strength{0.22f};
    float brush_scale{42.0f};
    float brush_strength{0.14f};
    float brush_bump_strength{0.16f};
    float brush_bump_distance{0.0018f};
    float pooling_strength{0.48f};
    float edge_patina_width{0.011f};
    float edge_patina_strength{0.58f};

    // Experiment 02: optical glaze-pooling attenuation driven by hf:sculpt_depth
    //   q = optical_pool_ratio * sculpt_depth
    //   w = clamp(q / optical_pool_ref_m, 0, 1)
    //   base_out = base_in * exp(-w * optical_pool_tau_rgb)
    float optical_pool_ratio{0.0f};
    float optical_pool_ref_m{0.0009f};
    Vec3f optical_pool_tau_rgb{0.0f, 0.0f, 0.0f};
    bool optical_pool_force_eval{false};

    // Experiment 03B: independent root-groove optical pooling driven by hf:groove_depth
    //   w = clamp(groove_depth / groove_pool_ref_m, 0, 1)
    //   warm:    base_out = base_in * exp(-w * groove_pool_tau_rgb)
    //   neutral: base_out = base_in * (Y(base_warm) / max(Y(base_in), 1e-6)) per pixel
    float groove_pool_ref_m{0.0f};
    Vec3f groove_pool_tau_rgb{0.0f, 0.0f, 0.0f};
    bool groove_pool_neutral_match_y{false};
    bool groove_pool_force_eval{false};
};

// Build museum-grade procedural Cycles SVM shaders for HF Scene IR ceramic archetypes.
[[nodiscard]] scene::ShaderGraph build_ceramic_material_graph(
    const CeramicMaterialParams &params);

// Neutral matte sculptor's grey clay override (no procedural bump) for Week 1 geometry inspection.
[[nodiscard]] scene::ShaderGraph build_grey_clay_graph(
    const CeramicMaterialParams &params);

// Seamless gallery ivory paper sweep backdrop shader.
[[nodiscard]] scene::ShaderGraph build_studio_backdrop_graph(
    const CeramicMaterialParams &params);

// Exact un-antialiased diagnostic emission shader encoding (phase_id, phase_proximity, inner_phase_id).
[[nodiscard]] scene::ShaderGraph build_phase_diagnostic_graph(bool is_phasetree);

// Exact un-antialiased diagnostic emission shader encoding (sculpt_depth_m, glaze_thickness_m, phase_id).
[[nodiscard]] scene::ShaderGraph build_sculpt_diagnostic_graph(bool is_phasetree);

// Exact un-antialiased diagnostic emission shader encoding (groove_depth_m, clamped_w, phase_id).
[[nodiscard]] scene::ShaderGraph build_groove_diagnostic_graph(bool is_phasetree, float groove_ref_m);

// Constant warm gallery world background dome shader.
[[nodiscard]] scene::ShaderGraph build_world_dome_graph(Vec3f color, float strength);

} // namespace psycles::apps::hf
