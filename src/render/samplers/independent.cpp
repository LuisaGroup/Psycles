#include <psycles/render/samplers/sampler.h>

#include <psycles/render/samplers/sample_dimensions.h>
#include <psycles/sampling/tabulated_sobol.h>

#include <utility>

namespace psycles::luisa_backend {

using namespace luisa::compute;

namespace {

[[nodiscard]] Float hash_to_unit_float(Expr<std::uint32_t> h) noexcept {
  return cast<float>(h >> 8u) * (1.0f / 16777216.0f);
}

[[nodiscard]] UInt pcg_mix(Expr<std::uint32_t> sample,
                           Expr<std::uint32_t> rng_hash,
                           Expr<std::uint32_t> dimension,
                           std::uint32_t component) noexcept {
  UInt v = sample * 747796405u + 2891336453u;
  v ^= rng_hash * 0x9e3779b1u;
  v = cycles_sampler::hash_hp_seeded_uint(
      v, (dimension * 4u + component) ^ 0x85ebca6bu);
  return cycles_sampler::hash_hp_uint(v ^ (v >> 13u));
}

class IndependentSamplerInstance final : public SamplerInstance {
private:
  contract::SamplerConfig _config;

public:
  explicit IndependentSamplerInstance(contract::SamplerConfig config) noexcept
      : _config{std::move(config)} {}

  [[nodiscard]] std::string_view name() const noexcept override {
    return "independent";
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
    return hash_to_unit_float(pcg_mix(sample, rng_hash, dimension, 0u));
  }

  [[nodiscard]] Float2 sample_2d(Expr<std::uint32_t> sample,
                                 Expr<std::uint32_t> rng_hash,
                                 Expr<std::uint32_t> dimension)
      const noexcept override {
    return make_float2(
        hash_to_unit_float(pcg_mix(sample, rng_hash, dimension, 0u)),
        hash_to_unit_float(pcg_mix(sample, rng_hash, dimension, 1u)));
  }

  [[nodiscard]] Float3 sample_3d(Expr<std::uint32_t> sample,
                                 Expr<std::uint32_t> rng_hash,
                                 Expr<std::uint32_t> dimension)
      const noexcept override {
    return make_float3(
        hash_to_unit_float(pcg_mix(sample, rng_hash, dimension, 0u)),
        hash_to_unit_float(pcg_mix(sample, rng_hash, dimension, 1u)),
        hash_to_unit_float(pcg_mix(sample, rng_hash, dimension, 2u)));
  }

  [[nodiscard]] Float4 sample_4d(Expr<std::uint32_t> sample,
                                 Expr<std::uint32_t> rng_hash,
                                 Expr<std::uint32_t> dimension)
      const noexcept override {
    return make_float4(
        hash_to_unit_float(pcg_mix(sample, rng_hash, dimension, 0u)),
        hash_to_unit_float(pcg_mix(sample, rng_hash, dimension, 1u)),
        hash_to_unit_float(pcg_mix(sample, rng_hash, dimension, 2u)),
        hash_to_unit_float(pcg_mix(sample, rng_hash, dimension, 3u)));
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

class IndependentSamplerPlugin final : public SamplerPlugin {
public:
  [[nodiscard]] std::string_view name() const noexcept override {
    return "independent";
  }
  [[nodiscard]] contract::SamplerKind kind() const noexcept override {
    return contract::SamplerKind::independent;
  }
  [[nodiscard]] std::shared_ptr<SamplerInstance> create(
      Device &, Stream &, const contract::SamplerConfig &config) const override {
    return std::make_shared<IndependentSamplerInstance>(config);
  }
};

} // namespace

namespace detail {
std::shared_ptr<const SamplerPlugin>
make_independent_sampler_plugin() noexcept {
  return std::make_shared<IndependentSamplerPlugin>();
}
} // namespace detail

} // namespace psycles::luisa_backend
