#pragma once

#include <cstdint>
#include <string>

namespace psycles::contract {

// A stable host plugin ID, resolved before JIT recording. Custom estimators
// follow exactly the same lookup path as the builtins.
struct IntegratorConfig {
    std::string plugin_name{"path"};
    std::uint32_t ao_samples{1u};
    float ao_distance{1.0f};
    std::int32_t bdpt_debug_s{-1};
    std::int32_t bdpt_debug_t{-1};
    std::uint32_t mlt_bootstrap_samples{65536u};
    std::uint32_t mlt_num_chains{0u};
    float mlt_large_step_prob{0.3f};
    float mlt_sigma{0.01f};
    float veach_bidir_prob{0.35f};
    float veach_lens_prob{0.25f};
    float veach_caustic_prob{0.20f};
    float veach_multichain_prob{0.10f};
    float veach_manifold_prob{0.10f};
    float veach_lens_r1{0.1f};
    float veach_lens_r2{0.05f};
    float veach_caustic_r1{0.0001f};
    float veach_caustic_r2{0.1f};
    std::uint32_t veach_manifold_max_iters{20u};
    float veach_manifold_tol{1.0e-5f};
    float veach_manifold_step_scale{1.0f};
    float gdpt_roughness_threshold{0.2f};
    float gdpt_min_distance{0.1f};
    float gdpt_alpha{0.2f};
    std::uint32_t gdpt_reconstruct_mode{0u}; // 0=L2 (unbiased), 1=L1 IRLS, 2=primal-only, 3=raw Gx, 4=raw Gy
    std::uint32_t gdpt_reconstruct_iters{100u};
    float gdpt_l1_eps{1.0e-4f};
    std::uint32_t restir_spatial_rounds{3u};
    std::uint32_t restir_spatial_neighbors{6u};
    float restir_spatial_radius{24.0f};
    std::uint32_t restir_m_cap{20u};
    bool restir_temporal_reuse{false};
    float restir_roughness_threshold{0.2f};
    float restir_min_distance{0.1f};
    float nrc_learning_rate{1.0e-2f};
    float nrc_ema_decay{0.99f};
    float nrc_area_spread_threshold{0.01f};
    std::uint32_t nrc_train_batch_size{4096u};
    std::uint32_t nrc_train_steps_per_pass{4u};
    std::uint32_t nrc_warmup_steps{16u};
    std::uint32_t nrc_hash_table_log2{15u};
    std::uint32_t nrc_train_suffix_bounces{4u};
    bool nrc_self_training{true};
    bool nrc_persist_weights{true};
    std::uint32_t nrc_mode{0u}; // 0=standard NRC, 1=cache_vis (primary hit), 2=path_only
    // Opt into the transport cache on the standard path tracer. The
    // standalone NRC estimator remains an independent comparison entry.
    bool use_nrc{false};

    [[nodiscard]] constexpr bool caches_path() const noexcept {
        return use_nrc && (nrc_mode & 0xffu) != 2u;
    }

    [[nodiscard]] bool operator==(const IntegratorConfig &) const noexcept = default;
};

} // namespace psycles::contract
