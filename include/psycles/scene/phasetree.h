#pragma once

#include <array>
#include <cstdint>
#include <string>
#include <vector>

#include <psycles/core/id.h>
#include <psycles/core/math.h>

namespace psycles::scene {

struct MaterialTag;
using MaterialId = Id<MaterialTag>;

inline constexpr std::uint32_t phasetree_max_phases = 8u;
inline constexpr std::uint32_t phasetree_empty_phase = 255u;

// Matches HatFactory HF-DSL v2 PhaseTree opcodes 1-to-1 so compiled blueprints
// run identically across Godot (real-time) and Psycles (offline path tracing).
enum class PhaseTreeOpCode : std::uint32_t {
    sphere = 0u,
    ellipsoid = 1u,
    capsule = 2u,
    rounded_cone = 3u,
    rounded_box = 4u,
    torus = 5u,
    hex_prism = 6u,
    gear_wheel = 7u,
    spline_tube = 8u,
    spline_ribbon = 9u,
    arch_vault = 10u,
    cylinder = 11u,
    hollow_bell = 12u,

    asym_warp = 16u,
    thumb_indent = 17u,
    clay_round = 18u,
    shell_offset = 19u,
    symmetry_mirror = 20u,
    polar_repeat = 21u,
    local_xform = 22u,
    sculpt_press = 23u,
    sculpt_brim_gesture = 24u,
    sculpt_groove_ring = 25u,
    sculpt_glaze_fracture = 26u,
    sculpt_paint_patch = 27u,

    pt_layered = 32u,
    pt_smooth_layered = 33u,
    pt_shrink = 34u,
    pt_remove = 35u,
    pt_interface = 36u,
    pt_push = 37u,
    pt_pop_over = 38u,
    pt_pop_under = 39u,
    pt_voronoi_chip = 40u,
    pt_drip_mask = 41u,
    pt_bound_skip = 42u
};

enum class PhaseTreeCombineOp : std::uint32_t {
    csg_union = 0u,
    csg_subtract = 1u,
    csg_intersect = 2u,
    csg_smin = 3u,
    csg_smax = 4u,
    csg_chamfer_union = 5u,
    csg_sintersect = 6u,

    pt_over = 8u,
    pt_under = 9u,
    pt_phase_smooth_over = 10u,
    pt_contact_smooth = 11u,
    pt_phase_diff = 12u,
    pt_change = 13u,
    pt_phase_intersect = 14u,
    pt_thin_shell = 15u
};

inline constexpr std::uint32_t phasetree_phase_flag_glass = 1u << 0u;
inline constexpr std::uint32_t phasetree_phase_flag_water = 1u << 1u;
inline constexpr std::uint32_t phasetree_phase_flag_ember = 1u << 2u;
inline constexpr std::uint32_t phasetree_phase_flag_lacquer = 1u << 3u;
inline constexpr std::uint32_t phasetree_phase_flag_kintsugi = 1u << 4u;

struct PhaseTreeOpDesc {
    std::array<float, 4u> p0{0.0f, 0.0f, 0.0f, 0.0f};
    std::array<float, 4u> p1{0.0f, 0.0f, 0.0f, 0.0f};
    std::array<float, 4u> p2{0.0f, 0.0f, 0.0f, 0.0f};
    std::uint32_t op_code{};
    std::uint32_t combine_op{};
    std::uint32_t mat_id{};
    std::uint32_t aux{};

    bool operator==(const PhaseTreeOpDesc &) const noexcept = default;
};

struct PhaseTreeGeometryDesc {
    std::string name;
    Vec3f bounds_min{-1.0f, -1.0f, -1.0f};
    Vec3f bounds_max{1.0f, 1.0f, 1.0f};
    // Optional tight sub-AABBs registered in the procedural BLAS; empty uses
    // the single [bounds_min, bounds_max] box.
    std::vector<std::array<Vec3f, 2u>> sub_bounds;
    std::vector<PhaseTreeOpDesc> ops;
    // Material slot i (0..7) binds the Cycles shader for PhaseTree phase i.
    std::vector<MaterialId> material_slots;
    std::array<std::uint32_t, phasetree_max_phases> phase_flags{};
    float surface_epsilon{1.0e-4f};
    float normal_epsilon{3.5e-4f};
    std::uint32_t max_steps{192u};
    std::uint32_t refine_steps{6u};
    float step_relaxation{0.92f};
};

} // namespace psycles::scene
