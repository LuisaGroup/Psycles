#pragma once

#include <algorithm>
#include <cmath>
#include <vector>

#include "../../../samplers/dimensions.h"
#include "../../../samplers/pcg.h"

#include "../bidir/common.h"

namespace psycles::render::detail::bidir {

inline constexpr std::uint32_t kMaxPSSDims = 128u;
inline constexpr std::uint32_t kPSSMLTStreams = 2u;
inline constexpr std::uint32_t kMMLTStreams = 4u;

struct PrimarySampleGpu {
  float value{};
  float backup_value{};
  luisa::uint last_mod_iter{};
  luisa::uint backup_iter{};
};

} // namespace psycles::render::detail::bidir

LUISA_STRUCT(psycles::render::detail::bidir::PrimarySampleGpu,
             value, backup_value, last_mod_iter, backup_iter){};

namespace psycles::render::detail::bidir {

// Host chain selection and device bootstrap must address the same candidate.
template<typename Seed, typename Index>
[[nodiscard]] inline auto mlt_boot_seed(const Seed &seed, const Index &index) noexcept {
  const auto base = samplers::pcg::hash(seed + 0x9e3779b9u);
  return samplers::pcg::hash(base ^ (index * 0xbf58476du + 1u));
}

[[nodiscard]] inline std::vector<std::uint32_t> mlt_stratified_resample_indices(
    const std::vector<float> &weights,
    std::uint32_t count,
    std::uint32_t seed) noexcept {
  std::vector<std::uint32_t> picks;
  if (count == 0u) {
    return picks;
  }
  picks.resize(count, 0u);
  if (weights.empty()) {
    return picks;
  }
  std::vector<double> cdf(weights.size(), 0.0);
  double total = 0.0;
  std::uint32_t last_nonzero = 0u;
  for (std::size_t i = 0u; i < weights.size(); ++i) {
    const float w = weights[i];
    if (w > 0.0f && std::isfinite(w)) {
      total += static_cast<double>(w);
      last_nonzero = static_cast<std::uint32_t>(i);
    }
    cdf[i] = total;
  }
  if (total <= 0.0) {
    return picks;
  }
  for (std::uint32_t k = 0u; k < count; ++k) {
    const double u =
        (static_cast<double>(k) + static_cast<double>(samplers::pcg::sample(seed, k))) /
        static_cast<double>(count);
    const double target = u * total;
    const auto it = std::upper_bound(cdf.begin(), cdf.end(), target);
    const std::uint32_t idx =
        it == cdf.end() ? last_nonzero
                        : std::min(static_cast<std::uint32_t>(it - cdf.begin()), last_nonzero);
    picks[k] = idx;
  }
  return picks;
}

[[nodiscard]] inline UInt mlt_mmlt_num_strategies(UInt d) noexcept {
  return select(d + 2u, 1u, d == 0u);
}

inline void mlt_sample_pixel(
    const Var<BidirCameraParams> &cam,
    Float ux, Float uy,
    UInt &out_px, UInt &out_py,
    Float2 &out_sub_u) noexcept {
  const Float fx = clamp(ux, 0.0f, 0.99999994f) * cast<float>(cam.window_w);
  const Float fy = clamp(uy, 0.0f, 0.99999994f) * cast<float>(cam.window_h);
  out_px = min(cast<luisa::uint>(fx), cam.window_w - 1u);
  out_py = min(cast<luisa::uint>(fy), cam.window_h - 1u);
  out_sub_u = make_float2(
      clamp(fx - cast<float>(out_px), 0.0f, 0.99999994f),
      clamp(fy - cast<float>(out_py), 0.0f, 0.99999994f));
}

// Lazy Kelemen PSSMLT sampler matching rrender/core/mlt_sampler.hpp.
// Interleaved layout: samples[dim * num_chains + chain_id] for coalesced GPU loads.
struct PssSamplerDsl {
  const BufferVar<PrimarySampleGpu> &samples;
  UInt chain_id;
  UInt num_chains;
  UInt current_iter{1u};
  UInt last_large_step_iter{1u};
  UInt max_used_dim{0u};
  Bool large_step{false};
  Bool is_replay{false};
  UInt replay_seed{0u};
  samplers::pcg::Stream *step_rng{nullptr};
  Float sigma{0.01f};

  [[nodiscard]] UInt slot(UInt dim) const noexcept {
    return dim * num_chains + chain_id;
  }

  void reset_samples() noexcept {
    UInt d = 0u;
    $while(d < kMaxPSSDims) {
      Var<PrimarySampleGpu> xi{};
      xi.value = 0.0f;
      xi.backup_value = 0.0f;
      xi.last_mod_iter = 0u;
      xi.backup_iter = 0u;
      samples.write(slot(d), xi);
      d += 1u;
    };
    max_used_dim = 0u;
    current_iter = 1u;
    last_large_step_iter = 1u;
    large_step = false;
  }

  void start_iteration(Bool is_large) noexcept {
    current_iter += 1u;
    large_step = is_large;
  }

  [[nodiscard]] Float perturb(Float value, UInt count) noexcept {
    const Float u1 = max(step_rng->next_float(), 1.0e-7f);
    const Float u2 = step_rng->next_float();
    const Float z = sqrt(-2.0f * log(u1)) * cos(kTwoPi * u2);
    Float v = value + sigma * sqrt(cast<float>(count)) * z;
    v = v - floor(v);
    return min(v, 0.99999994f);
  }

  [[nodiscard]] Float get_1d(UInt dim) noexcept {
    Float result = 0.0f;
    $if(is_replay) {
      const Float u = samplers::pcg::sample(replay_seed, dim);
      $if((num_chains > 0u) & (dim < kMaxPSSDims)) {
        Var<PrimarySampleGpu> xi{};
        xi.value = u;
        xi.backup_value = u;
        xi.last_mod_iter = current_iter;
        xi.backup_iter = current_iter;
        samples.write(slot(dim), xi);
        max_used_dim = max(max_used_dim, dim + 1u);
      };
      result = u;
    }
    $elif((num_chains == 0u) | (dim >= kMaxPSSDims)) {
      result = step_rng->next_float();
    }
    $else {
      const UInt idx = slot(dim);
      Var<PrimarySampleGpu> xi = samples.read(idx);
      $if(xi.last_mod_iter == current_iter) {
        result = xi.value;
      }
      $else {
        max_used_dim = max(max_used_dim, dim + 1u);
        $if(!large_step) {
          $if(xi.last_mod_iter < last_large_step_iter) {
            xi.value = step_rng->next_float();
          }
          $elif(xi.last_mod_iter < current_iter - 1u) {
            xi.value = perturb(xi.value, current_iter - 1u - xi.last_mod_iter);
          };
          xi.last_mod_iter = current_iter - 1u;
        };
        xi.backup_value = xi.value;
        xi.backup_iter = xi.last_mod_iter;
        xi.value = select(perturb(xi.value, 1u), step_rng->next_float(), large_step);
        xi.last_mod_iter = current_iter;
        samples.write(idx, xi);
        result = xi.value;
      };
    };
    return result;
  }

  void accept() noexcept {
    $if(large_step) {
      last_large_step_iter = current_iter;
    };
  }

  void reject() noexcept {
    const UInt limit = min(max_used_dim, kMaxPSSDims);
    UInt d = 0u;
    $while(d < limit) {
      const UInt idx = slot(d);
      Var<PrimarySampleGpu> xi = samples.read(idx);
      $if(xi.last_mod_iter == current_iter) {
        xi.value = xi.backup_value;
        xi.last_mod_iter = xi.backup_iter;
        samples.write(idx, xi);
      };
      d += 1u;
    };
    $if(current_iter > 0u) {
      current_iter -= 1u;
    };
  }
};

[[nodiscard]] inline UInt next_mlt_dimension(
    UInt &cursor, std::uint32_t stream_id, std::uint32_t num_streams) noexcept {
  const UInt dim = UInt{stream_id} + UInt{num_streams} * cursor;
  cursor += 1u;
  return dim;
}

// Resume from the logical chain's saved cursor. Bootstrap replay consumes
// the identical dimensions without touching the primary-sample buffer.
struct MltWalkStream {
  PssSamplerDsl &sampler;
  const Bool &write_pss;
  UInt &cursor;
  std::uint32_t stream_id;
  std::uint32_t num_streams;

  [[nodiscard]] Float operator()() const noexcept {
    const UInt dim = next_mlt_dimension(cursor, stream_id, num_streams);
    Float u = 0.0f;
    $if(write_pss) { u = sampler.get_1d(dim); }
    $else { u = samplers::pcg::sample(sampler.replay_seed, dim); };
    return u;
  }

  [[nodiscard]] Float next_float() const noexcept { return (*this)(); }
  [[nodiscard]] Float2 next_float2() const noexcept {
    return samplers::draw_2d([&] { return (*this)(); });
  }
};

struct MltStreamAdapter {
  PssSamplerDsl *sampler{nullptr};
  std::uint32_t stream_id{0u};
  std::uint32_t num_streams{kPSSMLTStreams};
  UInt cursor{0u};

  [[nodiscard]] Float next_float() noexcept {
    const UInt dim = next_mlt_dimension(cursor, stream_id, num_streams);
    return sampler->get_1d(dim);
  }

  [[nodiscard]] Float2 next_float2() noexcept {
    return samplers::draw_2d([&] { return next_float(); });
  }
};

// Replay-only lightweight sampler (no primary sample buffer needed during bootstrap!).
struct MltReplayStreamAdapter {
  UInt replay_seed;
  std::uint32_t stream_id{0u};
  std::uint32_t num_streams{kPSSMLTStreams};
  UInt cursor{0u};

  [[nodiscard]] Float next_float() noexcept {
    const UInt dim = next_mlt_dimension(cursor, stream_id, num_streams);
    return samplers::pcg::sample(replay_seed, dim);
  }

  [[nodiscard]] Float2 next_float2() noexcept {
    return samplers::draw_2d([&] { return next_float(); });
  }
};

} // namespace psycles::render::detail::bidir
