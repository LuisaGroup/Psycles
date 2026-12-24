#include <psycles/render/samplers/sampler.h>

#include <psycles/render/samplers/sample_dimensions.h>
#include <psycles/sampling/tabulated_sobol.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <numeric>
#include <utility>
#include <vector>

namespace psycles::luisa_backend {

using namespace luisa::compute;

namespace {

inline constexpr std::uint32_t kPmjPatternCount = 16u;
inline constexpr std::uint32_t kPmjSamplesPerPattern = 256u;
inline constexpr std::uint32_t kBlueNoiseRes = 64u;
inline constexpr std::uint32_t kBlueNoisePixels = kBlueNoiseRes * kBlueNoiseRes;

struct SplitMix64 {
  std::uint64_t state;
  explicit SplitMix64(std::uint64_t seed) noexcept : state{seed} {}

  [[nodiscard]] std::uint64_t next_u64() noexcept {
    std::uint64_t z = (state += 0x9e3779b97f4a7c15ull);
    z = (z ^ (z >> 30u)) * 0xbf58476d1ce4e5b9ull;
    z = (z ^ (z >> 27u)) * 0x94d049bb133111ebull;
    return z ^ (z >> 31u);
  }

  [[nodiscard]] std::uint32_t next_u32(std::uint32_t bound) noexcept {
    return bound > 0u ? static_cast<std::uint32_t>(next_u64() % bound) : 0u;
  }

  [[nodiscard]] float next_f32() noexcept {
    return static_cast<float>(next_u64() >> 40u) * (1.0f / 16777216.0f);
  }

  template <typename T>
  void shuffle(std::vector<T> &vec) noexcept {
    for (std::size_t i = vec.size(); i > 1u; --i) {
      const auto j = next_u32(static_cast<std::uint32_t>(i));
      std::swap(vec[i - 1u], vec[j]);
    }
  }
};

// Deterministically builds one exact PMJ(0,2) sequence of 256 2D points
// satisfying (0, k, 2) elementary stratification for all k = 1..8.
[[nodiscard]] std::vector<luisa::float2> generate_pmj02_pattern(
    std::uint64_t base_seed) {
  for (std::uint64_t attempt = 0u; attempt < 64u; ++attempt) {
    SplitMix64 rng{base_seed + attempt * 0x9e3779b97f4a7c15ull};
    std::vector<luisa::float2> pts;
    pts.reserve(kPmjSamplesPerPattern);
    pts.push_back(luisa::make_float2(rng.next_f32(), rng.next_f32()));

    bool failed = false;
    for (std::uint32_t k = 0u; k < 8u && !failed; ++k) {
      const std::uint32_t m = 1u << k;
      const std::uint32_t new_m = 2u * m;
      const std::uint32_t p = k + 1u;
      std::array<std::array<std::uint8_t, 256u>, 9u> occ{};
      auto mark = [&](float x, float y) noexcept {
        for (std::uint32_t a = 0u; a <= p; ++a) {
          const std::uint32_t b = p - a;
          const std::uint32_t ix =
              std::min(static_cast<std::uint32_t>(x * static_cast<float>(1u << a)),
                       (1u << a) - 1u);
          const std::uint32_t iy =
              std::min(static_cast<std::uint32_t>(y * static_cast<float>(1u << b)),
                       (1u << b) - 1u);
          occ[a][(ix << b) | iy] = 1u;
        }
      };
      auto is_free = [&](float x, float y) noexcept {
        for (std::uint32_t a = 1u; a < p; ++a) {
          const std::uint32_t b = p - a;
          const std::uint32_t ix =
              std::min(static_cast<std::uint32_t>(x * static_cast<float>(1u << a)),
                       (1u << a) - 1u);
          const std::uint32_t iy =
              std::min(static_cast<std::uint32_t>(y * static_cast<float>(1u << b)),
                       (1u << b) - 1u);
          if (occ[a][(ix << b) | iy] != 0u) {
            return false;
          }
        }
        return true;
      };
      for (const auto &pt : pts) {
        mark(pt.x, pt.y);
      }

      std::vector<std::pair<std::uint32_t, std::uint32_t>> sub_quadrants;
      sub_quadrants.reserve(m);
      const std::uint32_t s = 1u << (k / 2u);
      if ((k & 1u) == 0u) {
        std::vector<std::uint32_t> order(m);
        std::iota(order.begin(), order.end(), 0u);
        rng.shuffle(order);
        for (const std::uint32_t idx : order) {
          const auto &pt = pts[idx];
          const std::uint32_t qx =
              std::min(static_cast<std::uint32_t>(pt.x * static_cast<float>(2u * s)),
                       2u * s - 1u) ^
              1u;
          const std::uint32_t qy =
              std::min(static_cast<std::uint32_t>(pt.y * static_cast<float>(2u * s)),
                       2u * s - 1u) ^
              1u;
          sub_quadrants.emplace_back(qx, qy);
        }
      } else {
        std::vector<std::uint8_t> used_q(static_cast<std::size_t>(4u * s * s), 0u);
        for (const auto &pt : pts) {
          const std::uint32_t qx =
              std::min(static_cast<std::uint32_t>(pt.x * static_cast<float>(2u * s)),
                       2u * s - 1u);
          const std::uint32_t qy =
              std::min(static_cast<std::uint32_t>(pt.y * static_cast<float>(2u * s)),
                       2u * s - 1u);
          used_q[qx * (2u * s) + qy] = 1u;
        }
        std::vector<std::pair<std::uint32_t, std::uint32_t>> cells;
        cells.reserve(static_cast<std::size_t>(s * s));
        for (std::uint32_t cx = 0u; cx < s; ++cx) {
          for (std::uint32_t cy = 0u; cy < s; ++cy) {
            cells.emplace_back(cx, cy);
          }
        }
        rng.shuffle(cells);
        for (const auto [cx, cy] : cells) {
          std::vector<std::pair<std::uint32_t, std::uint32_t>> empty;
          for (std::uint32_t dx = 0u; dx < 2u; ++dx) {
            for (std::uint32_t dy = 0u; dy < 2u; ++dy) {
              const std::uint32_t qx = 2u * cx + dx;
              const std::uint32_t qy = 2u * cy + dy;
              if (used_q[qx * (2u * s) + qy] == 0u) {
                empty.emplace_back(qx, qy);
              }
            }
          }
          rng.shuffle(empty);
          for (const auto &q : empty) {
            sub_quadrants.push_back(q);
          }
        }
      }

      const std::uint32_t span = ((k & 1u) == 0u) ? s : (2u * s);
      std::vector<std::uint32_t> cand_x;
      std::vector<std::uint32_t> cand_y;
      cand_x.reserve(span);
      cand_y.reserve(span);
      for (const auto [qx, qy] : sub_quadrants) {
        cand_x.clear();
        cand_y.clear();
        for (std::uint32_t dx = 0u; dx < span; ++dx) {
          const std::uint32_t ix = qx * span + dx;
          if (occ[p][ix] == 0u) {
            cand_x.push_back(ix);
          }
        }
        for (std::uint32_t dy = 0u; dy < span; ++dy) {
          const std::uint32_t iy = qy * span + dy;
          if (occ[0u][iy] == 0u) {
            cand_y.push_back(iy);
          }
        }
        rng.shuffle(cand_x);
        rng.shuffle(cand_y);
        bool placed = false;
        const float inv_new_m = 1.0f / static_cast<float>(new_m);
        for (const std::uint32_t ix : cand_x) {
          for (const std::uint32_t iy : cand_y) {
            const float nx = (static_cast<float>(ix) + rng.next_f32()) * inv_new_m;
            const float ny = (static_cast<float>(iy) + rng.next_f32()) * inv_new_m;
            if (is_free(nx, ny)) {
              pts.push_back(luisa::make_float2(nx, ny));
              mark(nx, ny);
              placed = true;
              break;
            }
          }
          if (placed) {
            break;
          }
        }
        if (!placed) {
          failed = true;
          break;
        }
      }
    }
    if (!failed && pts.size() == kPmjSamplesPerPattern) {
      return pts;
    }
  }
  LUISA_ERROR_WITH_LOCATION("Failed to construct PMJ(0,2) sample table.");
}

// Fast deterministic toroidal Void-and-Cluster 64x64 blue-noise mask.
[[nodiscard]] std::vector<luisa::uint> generate_blue_noise_64x64() {
  constexpr int N = static_cast<int>(kBlueNoiseRes);
  constexpr int P = static_cast<int>(kBlueNoisePixels);
  constexpr float inv_two_sigma2 = 1.0f / (2.0f * 1.9f * 1.9f);
  constexpr int kRadius = 6;

  std::array<float, (2 * kRadius + 1) * (2 * kRadius + 1)> kernel{};
  for (int dy = -kRadius; dy <= kRadius; ++dy) {
    for (int dx = -kRadius; dx <= kRadius; ++dx) {
      const float d2 = static_cast<float>(dx * dx + dy * dy);
      kernel[(dy + kRadius) * (2 * kRadius + 1) + (dx + kRadius)] =
          std::exp(-d2 * inv_two_sigma2);
    }
  }

  std::vector<float> energy(static_cast<std::size_t>(P), 0.0f);
  std::vector<std::uint8_t> occupied(static_cast<std::size_t>(P), 0u);
  std::vector<std::uint32_t> rank(static_cast<std::size_t>(P), 0u);

  auto add_splat = [&](int px, int py, float sign) noexcept {
    for (int dy = -kRadius; dy <= kRadius; ++dy) {
      const int y = (py + dy + N) & (N - 1);
      const int row = y * N;
      const int krow = (dy + kRadius) * (2 * kRadius + 1);
      for (int dx = -kRadius; dx <= kRadius; ++dx) {
        const int x = (px + dx + N) & (N - 1);
        energy[row + x] += sign * kernel[krow + (dx + kRadius)];
      }
    }
  };

  SplitMix64 rng{0x243f6a8885a308d3ull};
  const int first = static_cast<int>(rng.next_u32(static_cast<std::uint32_t>(P)));
  occupied[first] = 1u;
  rank[first] = 0u;
  add_splat(first & (N - 1), first / N, 1.0f);

  for (int r = 1; r < P; ++r) {
    int best_idx = -1;
    float best_e = 1.0e30f;
    const int start = static_cast<int>(rng.next_u32(static_cast<std::uint32_t>(P)));
    for (int i = 0; i < P; ++i) {
      const int idx = (start + i) & (P - 1);
      if (occupied[idx] == 0u && energy[idx] < best_e) {
        best_e = energy[idx];
        best_idx = idx;
      }
    }
    occupied[best_idx] = 1u;
    rank[best_idx] = static_cast<std::uint32_t>(r);
    add_splat(best_idx & (N - 1), best_idx / N, 1.0f);
  }

  std::vector<luisa::uint> packed(static_cast<std::size_t>(P), 0u);
  for (int y = 0; y < N; ++y) {
    for (int x = 0; x < N; ++x) {
      const std::uint32_t rx = rank[y * N + x];
      const std::uint32_t ry =
          rank[((y + 23) & (N - 1)) * N + ((x + 37) & (N - 1))];
      const std::uint32_t qx = (rx << 4u) | (rx >> 8u);
      const std::uint32_t qy = (ry << 4u) | (ry >> 8u);
      packed[y * N + x] = (qx & 0xffffu) | ((qy & 0xffffu) << 16u);
    }
  }
  return packed;
}

class Pmj02BnSamplerInstance final : public SamplerInstance {
private:
  contract::SamplerConfig _config;
  Buffer<luisa::float2> _pmj_table;
  Buffer<luisa::uint> _blue_noise_mask;

  [[nodiscard]] Float2 eval_2d(Expr<std::uint32_t> sample,
                               Expr<std::uint32_t> rng_hash,
                               Expr<std::uint32_t> dim_pair) const noexcept {
    const UInt dim_hash = cycles_sampler::hash_hp_uint(dim_pair);
    const UInt cycle = sample >> 8u;
    const UInt in_pat = sample & (kPmjSamplesPerPattern - 1u);
    const UInt pattern =
        (dim_hash ^ (cycle * 0x9e3779b1u)) & (kPmjPatternCount - 1u);
    const Float2 base =
        Expr<Buffer<luisa::float2>>{_pmj_table}.read(
            pattern * kPmjSamplesPerPattern + in_pat);

    const UInt px = rng_hash & 63u;
    const UInt py = (rng_hash >> 6u) & 63u;
    const UInt pix_hi = rng_hash >> 12u;

    const UInt tx = (px + (dim_hash & 63u) + ((cycle * 17u) & 63u)) & 63u;
    const UInt ty =
        (py + ((dim_hash >> 6u) & 63u) + ((cycle * 31u) & 63u)) & 63u;
    const UInt bn =
        Expr<Buffer<luisa::uint>>{_blue_noise_mask}.read(tx | (ty << 6u));
    const Float bn_x = cast<float>(bn & 0xffffu) * (1.0f / 65536.0f);
    const Float bn_y = cast<float>(bn >> 16u) * (1.0f / 65536.0f);

    const UInt c_hash = cycles_sampler::hash_hp_seeded_uint(
        cycle ^ (dim_pair * 0x85ebca6bu), pix_hi ^ 0xc2b2ae35u);
    const Float cyc_x =
        select(0.0f, cast<float>(c_hash & 0xffffu) * (1.0f / 65536.0f),
               cycle != 0u);
    const Float cyc_y =
        select(0.0f, cast<float>(c_hash >> 16u) * (1.0f / 65536.0f),
               cycle != 0u);

    const Float2 shifted = base + make_float2(bn_x + cyc_x, bn_y + cyc_y);
    return fract(shifted);
  }

public:
  Pmj02BnSamplerInstance(Device &device, Stream &stream,
                         contract::SamplerConfig config)
      : _config{std::move(config)} {
    luisa::vector<luisa::float2> all_patterns;
    all_patterns.reserve(static_cast<std::size_t>(kPmjPatternCount) *
                         kPmjSamplesPerPattern);
    for (std::uint32_t p = 0u; p < kPmjPatternCount; ++p) {
      const auto pat =
          generate_pmj02_pattern(0x517cc1b727220a95ull ^
                                 (static_cast<std::uint64_t>(p + 1u) *
                                  0xbf58476d1ce4e5b9ull));
      for (const auto &v : pat) {
        all_patterns.push_back(v);
      }
    }
    const auto bn_mask = generate_blue_noise_64x64();
    _pmj_table = device.create_buffer<luisa::float2>(all_patterns.size());
    _blue_noise_mask = device.create_buffer<luisa::uint>(bn_mask.size());
    stream << _pmj_table.copy_from(luisa::span{all_patterns})
           << _blue_noise_mask.copy_from(luisa::span{bn_mask})
           << synchronize();
  }

  [[nodiscard]] std::string_view name() const noexcept override {
    return "pmj02bn";
  }
  [[nodiscard]] contract::SamplerConfig config() const noexcept override {
    return _config;
  }

  [[nodiscard]] bool prepare_for_total_samples(Device &, Stream &,
                                               std::uint32_t) override {
    return false;
  }

  [[nodiscard]] UInt pixel_hash(Expr<std::uint32_t> x, Expr<std::uint32_t> y,
                                Expr<std::uint32_t> seed) const noexcept override {
    // The first 256 samples only use the low 12 bits. Rotate the entire
    // periodic blue-noise tile by a seed-dependent translation so its
    // spatial structure and the PMJ order survive. Keep seed zero identical
    // and carry the other 20 bits into the later cycle rotations.
    const UInt phase = cycles_sampler::hash_hp_uint(seed) ^
                       cycles_sampler::hash_hp_uint(0u);
    const UInt px = (x + (phase & 63u)) & 63u;
    const UInt py = (y + ((phase >> 6u) & 63u)) & 63u;
    const UInt h = cycles_sampler::pixel_hash(x, y, phase >> 12u);
    return px | (py << 6u) | ((h & 0xfffffu) << 12u);
  }

  [[nodiscard]] Float sample_1d(Expr<std::uint32_t> sample,
                                Expr<std::uint32_t> rng_hash,
                                Expr<std::uint32_t> dimension)
      const noexcept override {
    return eval_2d(sample, rng_hash, dimension * 2u).x;
  }

  [[nodiscard]] Float2 sample_2d(Expr<std::uint32_t> sample,
                                 Expr<std::uint32_t> rng_hash,
                                 Expr<std::uint32_t> dimension)
      const noexcept override {
    return eval_2d(sample, rng_hash, dimension * 2u);
  }

  [[nodiscard]] Float3 sample_3d(Expr<std::uint32_t> sample,
                                 Expr<std::uint32_t> rng_hash,
                                 Expr<std::uint32_t> dimension)
      const noexcept override {
    const Float2 ab = eval_2d(sample, rng_hash, dimension * 2u);
    const Float2 cd = eval_2d(sample, rng_hash, dimension * 2u + 1u);
    return make_float3(ab.x, ab.y, cd.x);
  }

  [[nodiscard]] Float4 sample_4d(Expr<std::uint32_t> sample,
                                 Expr<std::uint32_t> rng_hash,
                                 Expr<std::uint32_t> dimension)
      const noexcept override {
    const Float2 ab = eval_2d(sample, rng_hash, dimension * 2u);
    const Float2 cd = eval_2d(sample, rng_hash, dimension * 2u + 1u);
    return make_float4(ab.x, ab.y, cd.x, cd.y);
  }

  [[nodiscard]] Float2 sample_branched_2d(
      Expr<std::uint32_t> sample, Expr<std::uint32_t> rng_hash,
      Expr<std::uint32_t> rng_offset, Expr<std::uint32_t> branch,
      Expr<std::uint32_t> branch_count,
      std::uint32_t dimension) const noexcept override {
    return sample_2d(sample * branch_count + branch, rng_hash,
                     cycles_sampler::path_state_dimension(rng_offset, dimension));
  }

  [[nodiscard]] Float sample_volume_expansion_order(
      Expr<std::uint32_t> sample,
      Expr<std::uint32_t> rng_offset) const noexcept override {
    return sample_1d(
        sample, 0u,
        cycles_sampler::path_state_dimension(
            rng_offset,
            sampling::tabulated_sobol::volume_expansion_order_dimension));
  }
};

class Pmj02BnSamplerPlugin final : public SamplerPlugin {
public:
  [[nodiscard]] std::string_view name() const noexcept override {
    return "pmj02bn";
  }
  [[nodiscard]] contract::SamplerKind kind() const noexcept override {
    return contract::SamplerKind::pmj02bn;
  }
  [[nodiscard]] std::shared_ptr<SamplerInstance> create(
      Device &device, Stream &stream,
      const contract::SamplerConfig &config) const override {
    return std::make_shared<Pmj02BnSamplerInstance>(device, stream, config);
  }
};

} // namespace

namespace detail {
std::shared_ptr<const SamplerPlugin> make_pmj02bn_sampler_plugin() noexcept {
  return std::make_shared<Pmj02BnSamplerPlugin>();
}
} // namespace detail

} // namespace psycles::luisa_backend
