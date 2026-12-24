#include <psycles/render/samplers/sampler.h>

#include <psycles/render/samplers/sample_dimensions.h>
#include <psycles/sampling/tabulated_sobol.h>

#include <utility>

namespace psycles::luisa_backend {

using namespace luisa::compute;

namespace {

class TabulatedSobolSamplerInstance final : public SamplerInstance {
private:
  contract::SamplerConfig _config;
  Buffer<luisa::float4> _table;
  Buffer<luisa::uint> _sequence_size_buf;
  std::uint32_t _allocated_seq{0u};
  std::uint32_t _uploaded_seq{0u};

  void upload_table(Device &device, Stream &stream, std::uint32_t sequence_size,
                    bool &reallocated) {
    const auto generated =
        sampling::tabulated_sobol::generate_table(sequence_size);
    luisa::vector<luisa::float4> table;
    table.reserve(generated.size());
    for (const auto s : generated) {
      table.emplace_back(luisa::make_float4(s.x, s.y, s.z, s.w));
    }
    if (!_table || sequence_size > _allocated_seq) {
      static constexpr std::uint32_t initial_allocated_seq = 1024u;
      const std::uint32_t alloc_seq =
          std::max(sequence_size, initial_allocated_seq);
      _table = device.create_buffer<luisa::float4>(
          static_cast<std::size_t>(alloc_seq) *
          sampling::tabulated_sobol::pattern_count);
      _allocated_seq = alloc_seq;
      reallocated = true;
    }
    if (!_sequence_size_buf) {
      _sequence_size_buf = device.create_buffer<luisa::uint>(1u);
      reallocated = true;
    }
    const luisa::uint seq_u = sequence_size;
    stream << _table.view(0u, table.size()).copy_from(luisa::span{table})
           << _sequence_size_buf.copy_from(luisa::span{&seq_u, 1u})
           << synchronize();
    _uploaded_seq = sequence_size;
  }

  [[nodiscard]] UInt active_sequence_size() const noexcept {
    return Expr<Buffer<luisa::uint>>{_sequence_size_buf}.read(0u);
  }

public:
  TabulatedSobolSamplerInstance(Device &device, Stream &stream,
                                contract::SamplerConfig config)
      : _config{std::move(config)} {
    bool ignored = false;
    upload_table(device, stream, sampling::tabulated_sobol::min_sequence_size,
                 ignored);
  }

  [[nodiscard]] std::string_view name() const noexcept override {
    return "tabulated_sobol";
  }
  [[nodiscard]] contract::SamplerConfig config() const noexcept override {
    return _config;
  }

  [[nodiscard]] bool prepare_for_total_samples(
      Device &device, Stream &stream, std::uint32_t total_samples) override {
    const auto needed_seq =
        sampling::tabulated_sobol::sequence_size_for_samples(total_samples);
    if (_table && _uploaded_seq == needed_seq) {
      return false;
    }
    bool reallocated = false;
    upload_table(device, stream, needed_seq, reallocated);
    return reallocated;
  }

  [[nodiscard]] UInt pixel_hash(Expr<std::uint32_t> x, Expr<std::uint32_t> y,
                                Expr<std::uint32_t> seed) const noexcept override {
    return cycles_sampler::pixel_hash(x, y, seed);
  }

  [[nodiscard]] Float sample_1d(Expr<std::uint32_t> sample,
                                Expr<std::uint32_t> rng_hash,
                                Expr<std::uint32_t> dimension)
      const noexcept override {
    return cycles_sampler::sample_1d(Expr<Buffer<luisa::float4>>{_table},
                                     active_sequence_size(), sample, rng_hash,
                                     dimension);
  }

  [[nodiscard]] Float2 sample_2d(Expr<std::uint32_t> sample,
                                 Expr<std::uint32_t> rng_hash,
                                 Expr<std::uint32_t> dimension)
      const noexcept override {
    return cycles_sampler::sample_2d(Expr<Buffer<luisa::float4>>{_table},
                                     active_sequence_size(), sample, rng_hash,
                                     dimension);
  }

  [[nodiscard]] Float3 sample_3d(Expr<std::uint32_t> sample,
                                 Expr<std::uint32_t> rng_hash,
                                 Expr<std::uint32_t> dimension)
      const noexcept override {
    return cycles_sampler::sample_3d(Expr<Buffer<luisa::float4>>{_table},
                                     active_sequence_size(), sample, rng_hash,
                                     dimension);
  }

  [[nodiscard]] Float4 sample_4d(Expr<std::uint32_t> sample,
                                 Expr<std::uint32_t> rng_hash,
                                 Expr<std::uint32_t> dimension)
      const noexcept override {
    return cycles_sampler::sample_4d(Expr<Buffer<luisa::float4>>{_table},
                                     active_sequence_size(), sample, rng_hash,
                                     dimension);
  }

  [[nodiscard]] Float2 sample_branched_2d(
      Expr<std::uint32_t> sample, Expr<std::uint32_t> rng_hash,
      Expr<std::uint32_t> rng_offset, Expr<std::uint32_t> branch,
      Expr<std::uint32_t> branch_count,
      std::uint32_t dimension) const noexcept override {
    return cycles_sampler::sample_branched_2d(
        Expr<Buffer<luisa::float4>>{_table}, active_sequence_size(), sample,
        rng_hash, rng_offset, branch, branch_count, dimension);
  }

  [[nodiscard]] Float sample_volume_expansion_order(
      Expr<std::uint32_t> sample,
      Expr<std::uint32_t> rng_offset) const noexcept override {
    return cycles_sampler::sample_volume_expansion_order(
        Expr<Buffer<luisa::float4>>{_table}, active_sequence_size(), sample,
        rng_offset);
  }
};

class TabulatedSobolSamplerPlugin final : public SamplerPlugin {
public:
  [[nodiscard]] std::string_view name() const noexcept override {
    return "tabulated_sobol";
  }
  [[nodiscard]] contract::SamplerKind kind() const noexcept override {
    return contract::SamplerKind::tabulated_sobol;
  }
  [[nodiscard]] std::shared_ptr<SamplerInstance> create(
      Device &device, Stream &stream,
      const contract::SamplerConfig &config) const override {
    return std::make_shared<TabulatedSobolSamplerInstance>(device, stream,
                                                           config);
  }
};

} // namespace

namespace detail {
std::shared_ptr<const SamplerPlugin>
make_tabulated_sobol_sampler_plugin() noexcept {
  return std::make_shared<TabulatedSobolSamplerPlugin>();
}
} // namespace detail

} // namespace psycles::luisa_backend
