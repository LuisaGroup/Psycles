#pragma once

#include "../../luisa/path_tracer_types.h"
#include "../math/fast_u32_div.h"

#include <algorithm>
#include <charconv>
#include <cstdint>
#include <cstdlib>
#include <locale>
#include <sstream>
#include <string>
#include <string_view>
#include <vector>

#include <luisa/dsl/builtin.h>
#include <luisa/dsl/sugar.h>
#include <luisa/dsl/syntax.h>
#include <luisa/runtime/buffer.h>

namespace psycles::luisa_backend::detail {

inline constexpr std::uint32_t kNeeRisTileSize = 16u;

[[nodiscard]] constexpr std::uint32_t nee_ris_probe_samples(std::uint32_t total) noexcept {
    return total < 8u ? 0u : (total < 16u ? 2u : 4u);
}

inline constexpr std::uint32_t kNeeRisDepthBands = 2u;
inline constexpr std::uint32_t kNeeRisStatStride = 6u;
inline constexpr float kNeeRisFixedScale = 1024.0f;

struct NeeRisBandAllowance {
    bool allow_primary{false};
    bool allow_indirect{false};

    [[nodiscard]] constexpr bool any() const noexcept {
        return allow_primary || allow_indirect;
    }
};

// Nonlinear sample clamping (min(X, C)) is strictly concave: lowering
// per-sample variance via RIS increases E[min(X, C)] relative to Cycles'
// 1-sample NEE estimator. With per-tile adaptive RIS (M in {1, max_m}),
// clamped depth bands both diverge in mean luminance from Cycles and develop
// 16x16 tile brightness seams where active and inactive tiles meet. Gate
// adaptive RIS independently per depth band (direct vs indirect clamp), while
// continuing to honor explicit uniform (non-adaptive) M > 1 requests.
[[nodiscard]] inline constexpr NeeRisBandAllowance
nee_ris_band_allowance(
    std::uint32_t nee_ris_candidates,
    bool nee_ris_adaptive,
    float sample_clamp_direct,
    float sample_clamp_indirect) noexcept {
    if (nee_ris_candidates == 1u) {
        return {};
    }
    if (nee_ris_candidates == 0u && !nee_ris_adaptive) {
        return {};
    }
    if (nee_ris_candidates > 1u && !nee_ris_adaptive) {
        return {.allow_primary = true, .allow_indirect = true};
    }
    return {
        .allow_primary = !(sample_clamp_direct > 0.0f),
        .allow_indirect = !(sample_clamp_indirect > 0.0f),
    };
}

[[nodiscard]] inline constexpr std::size_t
nee_ris_tile_count_x(std::uint32_t full_width) noexcept {
    const auto w = static_cast<std::size_t>(std::max(full_width, 1u));
    return std::max<std::size_t>((w + kNeeRisTileSize - 1u) / kNeeRisTileSize, 1u);
}

[[nodiscard]] inline constexpr std::size_t
nee_ris_tile_count_y(std::uint32_t full_height) noexcept {
    const auto h = static_cast<std::size_t>(std::max(full_height, 1u));
    return std::max<std::size_t>((h + kNeeRisTileSize - 1u) / kNeeRisTileSize, 1u);
}

[[nodiscard]] inline constexpr std::size_t
nee_ris_slot_count(std::uint32_t full_width, std::uint32_t full_height) noexcept {
    return nee_ris_tile_count_x(full_width) * nee_ris_tile_count_y(full_height) *
           kNeeRisDepthBands;
}

struct NeeRisTileTableBinding {
    const luisa::compute::Buffer<luisa::uint> *tile_m{nullptr};
    const luisa::compute::Buffer<luisa::uint> *tile_stats{nullptr};
    std::uint32_t warp_size{1u};

    [[nodiscard]] bool enabled() const noexcept {
        return tile_m != nullptr && tile_stats != nullptr;
    }

    static void atomic_add_pair(
        const luisa::compute::Expr<luisa::compute::Buffer<luisa::uint>>
            &stats,
        const luisa::compute::UInt &base,
        std::uint32_t off_count,
        std::uint32_t off_val,
        const luisa::compute::UInt &val,
        std::uint32_t warp_size) noexcept {
        if (warp_size <= 1u) {
            stats.atomic(base + off_count).fetch_add(1u);
            stats.atomic(base + off_val).fetch_add(val);
            return;
        }
        $if(luisa::compute::warp_active_all_equal(base)) {
            const auto count =
                luisa::compute::warp_active_count_bits(true);
            const auto sum = luisa::compute::warp_active_sum(val);
            $if(luisa::compute::warp_is_first_active_lane()) {
                stats.atomic(base + off_count).fetch_add(count);
                stats.atomic(base + off_val).fetch_add(sum);
            };
        } $else {
            stats.atomic(base + off_count).fetch_add(1u);
            stats.atomic(base + off_val).fetch_add(val);
        };
    }

    [[nodiscard]] luisa::compute::UInt slot_index(
        const luisa::compute::UInt &full_x,
        const luisa::compute::UInt &full_y,
        const luisa::compute::UInt &path_depth,
        const luisa::compute::Var<RenderKernelParameters> &params) const noexcept {
        const auto tiles_x = luisa::compute::max((params.full_width + 15u) >> 4u, 1u);
        const auto tiles_y = luisa::compute::max((params.full_height + 15u) >> 4u, 1u);
        const auto tx = luisa::compute::min(full_x >> 4u, tiles_x - 1u);
        const auto ty = luisa::compute::min(full_y >> 4u, tiles_y - 1u);
        const auto band = luisa::compute::select(0u, 1u, path_depth > 0u);
        return (ty * tiles_x + tx) * kNeeRisDepthBands + band;
    }

    [[nodiscard]] luisa::compute::UInt slot_index_from_local_pixel(
        const luisa::compute::UInt &local_pixel,
        const luisa::compute::UInt &path_depth,
        const luisa::compute::Var<RenderKernelParameters> &params) const noexcept {
        const auto w = luisa::compute::max(params.window_width, 1u);
        (void)w;
        const auto local_y = fast_div_u32(
            local_pixel, params.window_width_div_mul,
            params.window_width_div_shift);
        const auto local_x = local_pixel - local_y * w;
        return slot_index(local_x + params.window_x,
                          local_y + params.window_y,
                          path_depth, params);
    }

    [[nodiscard]] luisa::compute::UInt read_tile_m(
        const luisa::compute::UInt &full_x,
        const luisa::compute::UInt &full_y,
        const luisa::compute::UInt &path_depth,
        const luisa::compute::Var<RenderKernelParameters> &params) const noexcept {
        return (*tile_m)->read(slot_index(full_x, full_y, path_depth, params));
    }

    void record_eval(
        const luisa::compute::UInt &full_x,
        const luisa::compute::UInt &full_y,
        const luisa::compute::UInt &path_depth,
        const luisa::compute::Float &ess_norm,
        const luisa::compute::Var<RenderKernelParameters> &params) const noexcept {
        const auto base = slot_index(full_x, full_y, path_depth, params) * kNeeRisStatStride;
        const auto ess_q = (luisa::compute::clamp(ess_norm, 0.0f, 1.0f) *
                            kNeeRisFixedScale + 0.5f)
                               .cast<luisa::uint>();
        atomic_add_pair(luisa::compute::Expr<luisa::compute::Buffer<luisa::uint>>{
                            *tile_stats},
                        base, 0u, 1u, ess_q, warp_size);
    }

    void record_shadow_proposed_pixel(
        const luisa::compute::UInt &local_pixel,
        const luisa::compute::UInt &path_depth,
        const luisa::compute::Float3 &contrib_rgb,
        const luisa::compute::Var<RenderKernelParameters> &params) const noexcept {
        const auto base = slot_index_from_local_pixel(local_pixel, path_depth, params) *
                          kNeeRisStatStride;
        const auto luma = luisa::compute::max(
            0.2126f * luisa::compute::abs(contrib_rgb.x) +
                0.7152f * luisa::compute::abs(contrib_rgb.y) +
                0.0722f * luisa::compute::abs(contrib_rgb.z),
            0.0f);
        const auto g = luma / (luma + 0.5f);
        const auto eq = (luisa::compute::clamp(g, 0.0f, 1.0f) * kNeeRisFixedScale + 0.5f)
                            .cast<luisa::uint>();
        atomic_add_pair(luisa::compute::Expr<luisa::compute::Buffer<luisa::uint>>{
                            *tile_stats},
                        base, 2u, 3u, eq, warp_size);
    }

    void record_shadow_survived_pixel(
        const luisa::compute::UInt &local_pixel,
        const luisa::compute::UInt &path_depth,
        const luisa::compute::Float3 &contrib_rgb,
        const luisa::compute::Var<RenderKernelParameters> &params) const noexcept {
        const auto base = slot_index_from_local_pixel(local_pixel, path_depth, params) *
                          kNeeRisStatStride;
        const auto luma = luisa::compute::max(
            0.2126f * luisa::compute::abs(contrib_rgb.x) +
                0.7152f * luisa::compute::abs(contrib_rgb.y) +
                0.0722f * luisa::compute::abs(contrib_rgb.z),
            0.0f);
        const auto g = luma / (luma + 0.5f);
        const auto eq = (luisa::compute::clamp(g, 0.0f, 1.0f) * kNeeRisFixedScale + 0.5f)
                            .cast<luisa::uint>();
        atomic_add_pair(luisa::compute::Expr<luisa::compute::Buffer<luisa::uint>>{
                            *tile_stats},
                        base, 4u, 5u, eq, warp_size);
    }
};

struct NeeRisTileUpdateSummary {
    std::size_t slots{};
    std::uint32_t tiles_x{};
    std::uint32_t tiles_y{};
    std::uint32_t probe_spp{};
    std::uint32_t max_m{1u};
    std::size_t evaluated_primary{};
    std::size_t active_primary{};
    std::size_t evaluated_indirect{};
    std::size_t active_indirect{};
    std::size_t rejected_flat{};
    std::size_t rejected_occluded{};
    double mean_ess_evaluated{};
    double mean_ess_active{};
    double mean_vis_evaluated{};
    double mean_vis_active{};
};

[[nodiscard]] inline float parse_env_float_or(const char *name, float fallback) noexcept {
    if (const char *val = std::getenv(name); val && *val) {
        char *end = nullptr;
        const float parsed = std::strtof(val, &end);
        if (end != val && *end == '\0' && parsed >= 0.0f && parsed <= 1.0f) {
            return parsed;
        }
    }
    return fallback;
}

[[nodiscard]] inline NeeRisTileUpdateSummary compute_adaptive_nee_ris_tiles(
    const std::vector<luisa::uint> &stats,
    std::uint32_t full_width,
    std::uint32_t full_height,
    std::uint32_t probe_spp,
    std::uint32_t max_m,
    std::vector<luisa::uint> &out_tile_m,
    bool allow_primary = true,
    bool allow_indirect = true) {
    const auto tiles_x = static_cast<std::uint32_t>(nee_ris_tile_count_x(full_width));
    const auto tiles_y = static_cast<std::uint32_t>(nee_ris_tile_count_y(full_height));
    const std::size_t slots = static_cast<std::size_t>(tiles_x) * tiles_y * kNeeRisDepthBands;
    out_tile_m.assign(slots, 1u);

    const float default_ess_max = (max_m <= 4u) ? 0.42f : 0.32f;
    const float ess_max = parse_env_float_or("PSYCLES_NEE_RIS_ESS_MAX", default_ess_max);
    const float vis_cnt_min = parse_env_float_or("PSYCLES_NEE_RIS_VIS_CNT_MIN", 0.35f);
    const float vis_e_min = parse_env_float_or("PSYCLES_NEE_RIS_VIS_MIN", 0.42f);

    NeeRisTileUpdateSummary s{
        .slots = slots,
        .tiles_x = tiles_x,
        .tiles_y = tiles_y,
        .probe_spp = probe_spp,
        .max_m = max_m};
    double sum_ess_eval = 0.0;
    double sum_ess_act = 0.0;
    double sum_vis_eval = 0.0;
    double sum_vis_act = 0.0;
    std::size_t total_eval_slots = 0u;
    std::size_t total_act_slots = 0u;

    for (std::size_t slot = 0u; slot < slots; ++slot) {
        const std::size_t base = slot * kNeeRisStatStride;
        const std::uint32_t eval_cnt = (base + 5u < stats.size()) ? stats[base + 0u] : 0u;
        const std::uint32_t ess_sum = (base + 5u < stats.size()) ? stats[base + 1u] : 0u;
        const std::uint32_t prop_cnt = (base + 5u < stats.size()) ? stats[base + 2u] : 0u;
        const std::uint32_t prop_e = (base + 5u < stats.size()) ? stats[base + 3u] : 0u;
        const std::uint32_t surv_cnt = (base + 5u < stats.size()) ? stats[base + 4u] : 0u;
        const std::uint32_t surv_e = (base + 5u < stats.size()) ? stats[base + 5u] : 0u;
        if (eval_cnt < 8u || prop_cnt < 4u) {
            continue;
        }
        const bool is_indirect = (slot & 1u) != 0u;
        if ((!is_indirect && !allow_primary) || (is_indirect && !allow_indirect)) {
            continue;
        }
        if (is_indirect) {
            ++s.evaluated_indirect;
        } else {
            ++s.evaluated_primary;
        }
        const double mean_ess = static_cast<double>(ess_sum) /
                                (static_cast<double>(kNeeRisFixedScale) * eval_cnt);
        const double vis_cnt = static_cast<double>(surv_cnt) / prop_cnt;
        const double vis_e = prop_e > 0u
                                 ? static_cast<double>(surv_e) / prop_e
                                 : vis_cnt;
        sum_ess_eval += mean_ess;
        sum_vis_eval += vis_e;
        ++total_eval_slots;

        const bool skew_ok = mean_ess <= static_cast<double>(ess_max);
        const bool vis_ok = (vis_cnt >= static_cast<double>(vis_cnt_min)) &&
                            (vis_e >= static_cast<double>(vis_e_min));
        if (skew_ok && vis_ok) {
            out_tile_m[slot] = max_m;
            if (is_indirect) {
                ++s.active_indirect;
            } else {
                ++s.active_primary;
            }
            sum_ess_act += mean_ess;
            sum_vis_act += vis_e;
            ++total_act_slots;
        } else if (!skew_ok) {
            ++s.rejected_flat;
        } else {
            ++s.rejected_occluded;
        }
    }
    if (total_eval_slots > 0u) {
        s.mean_ess_evaluated = sum_ess_eval / static_cast<double>(total_eval_slots);
        s.mean_vis_evaluated = sum_vis_eval / static_cast<double>(total_eval_slots);
    }
    if (total_act_slots > 0u) {
        s.mean_ess_active = sum_ess_act / static_cast<double>(total_act_slots);
        s.mean_vis_active = sum_vis_act / static_cast<double>(total_act_slots);
    }
    return s;
}

[[nodiscard]] inline std::string format_nee_ris_tiles_json(
    const NeeRisTileUpdateSummary &s) {
    std::ostringstream out;
    out.imbue(std::locale::classic());
    out.precision(6);
    out << "{\"slots\":" << s.slots
        << ",\"tiles\":[" << s.tiles_x << ',' << s.tiles_y << ']'
        << ",\"probe_spp\":" << s.probe_spp
        << ",\"max_m\":" << s.max_m
        << ",\"evaluated_primary\":" << s.evaluated_primary
        << ",\"active_primary\":" << s.active_primary
        << ",\"evaluated_indirect\":" << s.evaluated_indirect
        << ",\"active_indirect\":" << s.active_indirect
        << ",\"rejected_flat\":" << s.rejected_flat
        << ",\"rejected_occluded\":" << s.rejected_occluded
        << ",\"mean_ess_evaluated\":" << s.mean_ess_evaluated
        << ",\"mean_ess_active\":" << s.mean_ess_active
        << ",\"mean_vis_evaluated\":" << s.mean_vis_evaluated
        << ",\"mean_vis_active\":" << s.mean_vis_active
        << '}';
    return out.str();
}

} // namespace psycles::luisa_backend::detail
