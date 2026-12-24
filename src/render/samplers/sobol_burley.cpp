#include <psycles/render/samplers/sampler.h>

#include <psycles/render/samplers/sample_dimensions.h>
#include <psycles/sampling/tabulated_sobol.h>

#include <array>
#include <cstdint>
#include <utility>

namespace psycles::luisa_backend {

using namespace luisa::compute;

namespace {

constexpr std::uint32_t bitrev32_host(std::uint32_t x) noexcept {
  x = ((x >> 1u) & 0x55555555u) | ((x & 0x55555555u) << 1u);
  x = ((x >> 2u) & 0x33333333u) | ((x & 0x33333333u) << 2u);
  x = ((x >> 4u) & 0x0f0f0f0fu) | ((x & 0x0f0f0f0fu) << 4u);
  x = ((x >> 8u) & 0x00ff00ffu) | ((x & 0x00ff00ffu) << 8u);
  return (x >> 16u) | (x << 16u);
}

// Reversed-bit Sobol direction tables for dimensions 1, 2, 3:
// - dim 1: s=1, a=0 (x+1),     m={1}       (exact match to cycles_sampler)
// - dim 2: s=2, a=1 (x^2+x+1), m={1, 3}    (exact match to cycles_sampler)
// - dim 3: s=3, a=1 (x^3+x+1), m={1, 1, 5} (t<=1 across all 6 2D projections)
constexpr std::array<std::uint32_t, 96u>
make_sobol_burley_directions_1_2_3() noexcept {
  std::array<std::uint32_t, 96u> out{};
  for (std::size_t i = 0u; i < 64u; ++i) {
    out[i] = cycles_sampler::sobol_burley_directions_1_2[i];
  }
  std::array<std::uint32_t, 32u> msb{};
  msb[0u] = 1u << 31u;
  msb[1u] = 1u << 30u;
  msb[2u] = 5u << 29u;
  for (std::uint32_t k = 3u; k < 32u; ++k) {
    // s=3, a=1 => x^3 + x + 1: v[k] = v[k-3] ^ (v[k-3] >> 3) ^ v[k-2]
    msb[k] = msb[k - 3u] ^ (msb[k - 3u] >> 3u) ^ msb[k - 2u];
  }
  for (std::uint32_t k = 0u; k < 32u; ++k) {
    out[64u + k] = bitrev32_host(msb[k]);
  }
  return out;
}

inline constexpr std::array<std::uint32_t, 96u> sobol_burley_directions_1_2_3 =
    make_sobol_burley_directions_1_2_3();

static_assert(sobol_burley_directions_1_2_3[64u] == 0x00000001u);
static_assert(sobol_burley_directions_1_2_3[65u] == 0x00000002u);
static_assert(sobol_burley_directions_1_2_3[66u] == 0x00000005u);

[[nodiscard]] Float sobol_burley_dim(
    UInt reversed_index, std::uint32_t dim, UInt scramble_seed,
    const Expr<Buffer<std::uint32_t>> &directions) noexcept {
  UInt result = 0u;
  if (dim == 0u) {
    result = cycles_sampler::reverse_bits(reversed_index);
  } else {
    const auto table_offset = static_cast<std::uint32_t>((dim - 1u) * 32u);
    UInt bit = 0u;
    $while(reversed_index != 0u) {
      const auto zeros = luisa::compute::clz(reversed_index);
      result ^= directions.read(table_offset + bit + zeros);
      bit += zeros + 1u;
      reversed_index <<= zeros;
      reversed_index <<= 1u;
    };
  }
  result = cycles_sampler::reverse_bits(
      cycles_sampler::reversed_bit_owen(result, scramble_seed));
  return cast<float>(result) * (1.0f / 4294967808.0f);
}

class SobolBurleySamplerInstance final : public SamplerInstance {
private:
  contract::SamplerConfig _config;
  Buffer<std::uint32_t> _directions_buffer;
  [[nodiscard]] Expr<Buffer<std::uint32_t>> directions() const noexcept {
    return Expr<Buffer<std::uint32_t>>{_directions_buffer};
  }

  [[nodiscard]] UInt prepare_index(Expr<std::uint32_t> sample,
                                   Expr<std::uint32_t> rng_hash,
                                   Expr<std::uint32_t> dimension,
                                   UInt &seed_out) const noexcept {
    seed_out = rng_hash ^ cycles_sampler::hash_hp_uint(dimension);
    return cycles_sampler::reversed_bit_owen(
        cycles_sampler::reverse_bits(sample), seed_out ^ 0xcaa726acu);
  }

public:
  SobolBurleySamplerInstance(Device &device, Stream &stream,
                             contract::SamplerConfig config) noexcept
      : _config{std::move(config)} {
    _directions_buffer = device.create_buffer<std::uint32_t>(
        sobol_burley_directions_1_2_3.size());
    stream << _directions_buffer.copy_from(
                  luisa::span{sobol_burley_directions_1_2_3})
           << synchronize();
  }

  [[nodiscard]] std::string_view name() const noexcept override {
    return "sobol_burley";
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
    return cycles_sampler::pixel_hash(x, y, seed);
  }

  [[nodiscard]] Float sample_1d(Expr<std::uint32_t> sample,
                                Expr<std::uint32_t> rng_hash,
                                Expr<std::uint32_t> dimension)
      const noexcept override {
    UInt seed = 0u;
    const UInt idx = prepare_index(sample, rng_hash, dimension, seed);
    return sobol_burley_dim(idx, 0u, seed ^ 0x9e78e391u, directions());
  }

  [[nodiscard]] Float2 sample_2d(Expr<std::uint32_t> sample,
                                 Expr<std::uint32_t> rng_hash,
                                 Expr<std::uint32_t> dimension)
      const noexcept override {
    UInt seed = 0u;
    const UInt idx = prepare_index(sample, rng_hash, dimension, seed);
    return make_float2(sobol_burley_dim(idx, 0u, seed ^ 0x9e78e391u, directions()),
                       sobol_burley_dim(idx, 1u, seed ^ 0x67c33241u, directions()));
  }

  [[nodiscard]] Float3 sample_3d(Expr<std::uint32_t> sample,
                                 Expr<std::uint32_t> rng_hash,
                                 Expr<std::uint32_t> dimension)
      const noexcept override {
    UInt seed = 0u;
    const UInt idx = prepare_index(sample, rng_hash, dimension, seed);
    return make_float3(sobol_burley_dim(idx, 0u, seed ^ 0x9e78e391u, directions()),
                       sobol_burley_dim(idx, 1u, seed ^ 0x67c33241u, directions()),
                       sobol_burley_dim(idx, 2u, seed ^ 0x78c395c5u, directions()));
  }

  [[nodiscard]] Float4 sample_4d(Expr<std::uint32_t> sample,
                                 Expr<std::uint32_t> rng_hash,
                                 Expr<std::uint32_t> dimension)
      const noexcept override {
    UInt seed = 0u;
    const UInt idx = prepare_index(sample, rng_hash, dimension, seed);
    return make_float4(sobol_burley_dim(idx, 0u, seed ^ 0x9e78e391u, directions()),
                       sobol_burley_dim(idx, 1u, seed ^ 0x67c33241u, directions()),
                       sobol_burley_dim(idx, 2u, seed ^ 0x78c395c5u, directions()),
                       sobol_burley_dim(idx, 3u, seed ^ 0x4b93a7d3u, directions()));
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

class SobolBurleySamplerPlugin final : public SamplerPlugin {
public:
  [[nodiscard]] std::string_view name() const noexcept override {
    return "sobol_burley";
  }
  [[nodiscard]] contract::SamplerKind kind() const noexcept override {
    return contract::SamplerKind::sobol_burley;
  }
  [[nodiscard]] std::shared_ptr<SamplerInstance> create(
      Device &device, Stream &stream,
      const contract::SamplerConfig &config) const override {
    return std::make_shared<SobolBurleySamplerInstance>(device, stream, config);
  }
};

} // namespace

namespace detail {
std::shared_ptr<const SamplerPlugin>
make_sobol_burley_sampler_plugin() noexcept {
  return std::make_shared<SobolBurleySamplerPlugin>();
}
} // namespace detail

} // namespace psycles::luisa_backend
