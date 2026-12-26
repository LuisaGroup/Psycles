#pragma once

#include "types.h"

#include <psycles/scene/render.h>

#include <optional>

namespace psycles::render::detail::gdpt {

struct PoissonStorage {
  Buffer<float> image, primal, gx, gy;
  Buffer<float> wp, wx, wy;
};

class GdptPoissonSolver {
public:
  GdptPoissonSolver() = default;

  void initialize(Device &device, bool enable_cache = true);

  void solve(Stream &stream,
             const PoissonStorage &storage,
             const Buffer<float> &accum_primal,
             const Buffer<float> &accum_gx,
             const Buffer<float> &accum_gy,
             const Buffer<float> &accum_transparency,
             BufferView<luisa::float4> combined,
             BufferView<luisa::uint> sample_count,
             std::uint32_t width,
             std::uint32_t height,
             std::uint32_t total_samples,
             const scene::IntegratorConfig &cfg);

private:
  void ensure_kernels(Device &device, bool is_cpu);

  bool _enable_cache{true};

  std::optional<Shader1D<
      Buffer<float>, Buffer<float>, Buffer<float>,
      Buffer<float>, Buffer<float>, Buffer<float>, Buffer<float>,
      std::uint32_t, float>> _init_avg_k;

  std::optional<Shader2D<
      Buffer<float>, Buffer<float>, Buffer<float>, Buffer<float>,
      Buffer<float>,
      std::uint32_t, std::uint32_t, float, float, float, std::uint32_t>> _l2_rbsor_k;

  std::optional<Shader2D<
      Buffer<float>, Buffer<float>, Buffer<float>, Buffer<float>,
      Buffer<float>, Buffer<float>, Buffer<float>, Buffer<float>,
      std::uint32_t, std::uint32_t, float, float, float>> _l1_weights_k;

  std::optional<Shader2D<
      Buffer<float>, Buffer<float>, Buffer<float>, Buffer<float>,
      Buffer<float>, Buffer<float>, Buffer<float>, Buffer<float>,
      std::uint32_t, std::uint32_t, float, float, std::uint32_t>> _l1_rbsor_k;

  std::optional<Shader1D<
      Buffer<float>, Buffer<float>, Buffer<luisa::float4>, Buffer<luisa::uint>,
      std::uint32_t, std::uint32_t>> _write_combined_k;
};

} // namespace psycles::render::detail::gdpt
