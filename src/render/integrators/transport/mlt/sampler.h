#pragma once

#include "../../../samplers/dimensions.h"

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

[[nodiscard]] inline std::uint32_t host_mlt_boot_seed(std::uint32_t base_seed,
                                                      std::uint32_t idx) noexcept {
  return host_pcg_hash32(host_pcg_hash32(base_seed + 0x9e3779b9u) ^ (idx * 0xbf58476du + 1u));
}

[[nodiscard]] inline std::uint32_t host_mlt_chain_seed(std::uint32_t base_seed,
                                                       std::uint32_t chain_idx) noexcept {
  return host_pcg_hash32(host_pcg_hash32(base_seed + 0x517cc1b7u) ^ (chain_idx * 0x94d049bbu + 1u));
}

[[nodiscard]] inline UInt dsl_mlt_boot_seed(UInt base_seed, UInt idx) noexcept {
  return pcg_hash32(pcg_hash32(base_seed + 0x9e3779b9u) ^ (idx * 0xbf58476du + 1u));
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
  PcgRngDsl *step_rng{nullptr};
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
      const Float u = dsl_hash_float(replay_seed, dim);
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
    $else { u = dsl_hash_float(sampler.replay_seed, dim); };
    return u;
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
    return dsl_hash_float(replay_seed, dim);
  }

  [[nodiscard]] Float2 next_float2() noexcept {
    return samplers::draw_2d([&] { return next_float(); });
  }
};

} // namespace psycles::render::detail::bidir
