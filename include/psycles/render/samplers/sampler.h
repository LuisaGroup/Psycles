#pragma once

#if !defined(PSYCLES_WITH_LUISA)
#error "Include <psycles/render/samplers/sampler.h> through the Psycles::luisa target."
#endif

#include <psycles/scene/render.h>

#include <cstdint>
#include <memory>
#include <mutex>
#include <string_view>
#include <vector>

#include <luisa/dsl/syntax.h>
#include <luisa/luisa-compute.h>

namespace psycles::luisa_backend {

// Host-polymorphic sampler plugin contract recorded during Luisa DSL AST build.
// Zero virtual dispatch or runtime branches in generated GPU/CPU kernels.
class SamplerInstance {
public:
  virtual ~SamplerInstance() noexcept = default;

  [[nodiscard]] virtual std::string_view name() const noexcept = 0;
  [[nodiscard]] virtual contract::SamplerConfig config() const noexcept = 0;

  // Ensures any sampler-owned GPU tables cover `total_samples`.
  // Returns true ONLY if a captured GPU buffer handle was reallocated and the
  // session kernel/executor must be rebuilt to rebind the new handle.
  [[nodiscard]] virtual bool prepare_for_total_samples(
      luisa::compute::Device &device,
      luisa::compute::Stream &stream,
      std::uint32_t total_samples) = 0;

  [[nodiscard]] virtual luisa::compute::UInt pixel_hash(
      luisa::compute::Expr<std::uint32_t> x,
      luisa::compute::Expr<std::uint32_t> y,
      luisa::compute::Expr<std::uint32_t> seed) const noexcept = 0;

  [[nodiscard]] virtual luisa::compute::Float sample_1d(
      luisa::compute::Expr<std::uint32_t> sample,
      luisa::compute::Expr<std::uint32_t> rng_hash,
      luisa::compute::Expr<std::uint32_t> dimension) const noexcept = 0;

  [[nodiscard]] virtual luisa::compute::Float2 sample_2d(
      luisa::compute::Expr<std::uint32_t> sample,
      luisa::compute::Expr<std::uint32_t> rng_hash,
      luisa::compute::Expr<std::uint32_t> dimension) const noexcept = 0;

  [[nodiscard]] virtual luisa::compute::Float3 sample_3d(
      luisa::compute::Expr<std::uint32_t> sample,
      luisa::compute::Expr<std::uint32_t> rng_hash,
      luisa::compute::Expr<std::uint32_t> dimension) const noexcept = 0;

  [[nodiscard]] virtual luisa::compute::Float4 sample_4d(
      luisa::compute::Expr<std::uint32_t> sample,
      luisa::compute::Expr<std::uint32_t> rng_hash,
      luisa::compute::Expr<std::uint32_t> dimension) const noexcept = 0;

  [[nodiscard]] virtual luisa::compute::Float2 sample_branched_2d(
      luisa::compute::Expr<std::uint32_t> sample,
      luisa::compute::Expr<std::uint32_t> rng_hash,
      luisa::compute::Expr<std::uint32_t> rng_offset,
      luisa::compute::Expr<std::uint32_t> branch,
      luisa::compute::Expr<std::uint32_t> branch_count,
      std::uint32_t dimension) const noexcept = 0;

  [[nodiscard]] virtual luisa::compute::Float sample_volume_expansion_order(
      luisa::compute::Expr<std::uint32_t> sample,
      luisa::compute::Expr<std::uint32_t> rng_offset) const noexcept = 0;
};

class SamplerPlugin {
public:
  virtual ~SamplerPlugin() noexcept = default;
  [[nodiscard]] virtual std::string_view name() const noexcept = 0;
  [[nodiscard]] virtual contract::SamplerKind kind() const noexcept = 0;
  [[nodiscard]] virtual std::shared_ptr<SamplerInstance> create(
      luisa::compute::Device &device,
      luisa::compute::Stream &stream,
      const contract::SamplerConfig &config) const = 0;
};

class SamplerRegistry final {
private:
  mutable std::mutex _mutex;
  std::vector<std::shared_ptr<const SamplerPlugin>> _plugins;
  SamplerRegistry() noexcept;

public:
  [[nodiscard]] static SamplerRegistry &instance() noexcept;

  void register_plugin(std::shared_ptr<const SamplerPlugin> plugin);
  [[nodiscard]] std::shared_ptr<const SamplerPlugin> find(
      std::string_view name) const noexcept;
  [[nodiscard]] std::shared_ptr<const SamplerPlugin> find(
      const contract::SamplerConfig &config) const noexcept;
  [[nodiscard]] std::shared_ptr<SamplerInstance> create(
      luisa::compute::Device &device,
      luisa::compute::Stream &stream,
      const contract::SamplerConfig &config) const;
};

[[nodiscard]] std::string_view default_sampler_plugin_name(
    contract::SamplerKind kind) noexcept;

} // namespace psycles::luisa_backend
