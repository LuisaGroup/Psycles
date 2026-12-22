#pragma once

#include "gdpt_types.h"

#include <psycles/contract/render.h>

#include <optional>

namespace psycles::luisa_backend::detail::gdpt {

class GdptPoissonSolver {
public:
  GdptPoissonSolver() = default;

  void initialize(Device &device, bool enable_cache = true);

  void solve(Device &device,
             Stream &stream,
             const Buffer<float> &accum_primal,
             const Buffer<float> &accum_gx,
             const Buffer<float> &accum_gy,
             BufferView<luisa::float4> combined,
             BufferView<luisa::uint> sample_count,
             std::uint32_t width,
             std::uint32_t height,
             std::uint32_t total_samples,
             const contract::IntegratorConfig &cfg);

private:
  void ensure_buffers(Device &device, std::uint32_t pixel_count, bool need_l1);
  void ensure_kernels(Device &device, bool is_cpu);

  bool _enable_cache{true};
  std::uint32_t _alloc_pixels{0u};
  bool _has_l1_buffers{false};

  Buffer<float> _I;
  Buffer<float> _P_avg;
  Buffer<float> _Gx_avg;
  Buffer<float> _Gy_avg;
  Buffer<float> _wp;
  Buffer<float> _wx;
  Buffer<float> _wy;

  std::optional<Shader1D<
      Buffer<float>, Buffer<float>, Buffer<float>,
      Buffer<float>, Buffer<float>, Buffer<float>, Buffer<float>,
      std::uint32_t, float>> _init_avg_k;

  std::optional<Shader2D<
      Buffer<float>, Buffer<float>, Buffer<float>, Buffer<float>,
      std::uint32_t, std::uint32_t, float, float, std::uint32_t>> _l2_rbsor_k;

  std::optional<Shader2D<
      Buffer<float>, Buffer<float>, Buffer<float>, Buffer<float>,
      Buffer<float>, Buffer<float>, Buffer<float>,
      std::uint32_t, std::uint32_t, float, float>> _l1_weights_k;

  std::optional<Shader2D<
      Buffer<float>, Buffer<float>, Buffer<float>, Buffer<float>,
      Buffer<float>, Buffer<float>, Buffer<float>,
      std::uint32_t, std::uint32_t, float, std::uint32_t>> _l1_rbsor_k;

  std::optional<Shader1D<
      Buffer<float>, Buffer<luisa::float4>, Buffer<luisa::uint>,
      std::uint32_t, std::uint32_t>> _write_combined_k;
};

} // namespace psycles::luisa_backend::detail::gdpt
