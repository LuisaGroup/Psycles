#include "poisson.h"

#include <psycles/platform/device_execution.h>

#include <algorithm>
#include <cmath>

namespace psycles::render::detail::gdpt {

void GdptPoissonSolver::initialize(Device &device, bool enable_cache) {
  _enable_cache = enable_cache;
  const bool is_cpu = platform::execution_policy(device).is_scalar_cpu();
  ensure_kernels(device, is_cpu);
}

void GdptPoissonSolver::ensure_kernels(Device &device, bool is_cpu) {
  if (_write_combined_k) {
    return;
  }
  const std::uint32_t block1d = is_cpu ? 64u : 128u;
  const std::uint32_t bx = is_cpu ? 8u : 16u;
  constexpr std::uint32_t by = 8u;
  const ShaderOption opt{.enable_cache = _enable_cache};

  {
    Kernel1D k = [block1d](BufferFloat accum_p,
                           BufferFloat accum_gx,
                           BufferFloat accum_gy,
                           BufferFloat I_buf,
                           BufferFloat P_avg,
                           BufferFloat Gx_avg,
                           BufferFloat Gy_avg,
                           UInt pixel_count,
                           Float inv_samples) noexcept {
      set_block_size(block1d);
      const UInt pix = dispatch_x();
      $if(pix < pixel_count) {
        const Float3 p = gdpt_read_rgb3(accum_p, pix) * inv_samples;
        const Float3 gx = gdpt_read_rgb3(accum_gx, pix) * inv_samples;
        const Float3 gy = gdpt_read_rgb3(accum_gy, pix) * inv_samples;
        const Float3 ps = select(make_float3(0.0f), p, bidir::is_finite3(p));
        const Float3 gxs = select(make_float3(0.0f), gx, bidir::is_finite3(gx));
        const Float3 gys = select(make_float3(0.0f), gy, bidir::is_finite3(gy));
        gdpt_write_rgb3(P_avg, pix, ps);
        gdpt_write_rgb3(Gx_avg, pix, gxs);
        gdpt_write_rgb3(Gy_avg, pix, gys);
        gdpt_write_rgb3(I_buf, pix, ps);
      };
    };
    k.function()->set_name("gdpt_poisson_init_avg");
    _init_avg_k = device.compile(k, opt);
  }

  {
    Kernel2D k = [bx, by](BufferFloat I_buf,
                          BufferFloat P_avg,
                          BufferFloat Gx_avg,
                          BufferFloat Gy_avg,
                          BufferFloat accum_transparency,
                          UInt width,
                          UInt height,
                          Float alpha2,
                          Float omega,
                          Float full_trans_thresh,
                          UInt parity) noexcept {
      set_block_size(bx, by);
      const UInt x = dispatch_x();
      const UInt y = dispatch_y();
      // Empty exterior Omega^c: Alpha == 0 across all samples AND zero primal radiance.
      // Partially transparent pixels and transparent pixels with real emitted/volume
      // radiance stay inside the active Poisson domain; output RGB is never multiplied by Alpha.
      const auto is_empty_bg = [&](UInt idx) noexcept -> Bool {
        return (accum_transparency.read(idx) >= full_trans_thresh) &
               bidir::is_black(gdpt_read_rgb3(P_avg, idx));
      };
      $if((x < width) & (y < height) & (((x + y) & 1u) == parity)) {
        const UInt pix = y * width + x;
        $if(!is_empty_bg(pix)) {
          Float3 rhs = gdpt_read_rgb3(P_avg, pix) * alpha2;
          Float diag = alpha2;
          $if(x + 1u < width) {
            $if(!is_empty_bg(pix + 1u)) {
              rhs += gdpt_read_rgb3(I_buf, pix + 1u) - gdpt_read_rgb3(Gx_avg, pix);
              diag += 1.0f;
            };
          };
          $if(x > 0u) {
            $if(!is_empty_bg(pix - 1u)) {
              rhs += gdpt_read_rgb3(I_buf, pix - 1u) + gdpt_read_rgb3(Gx_avg, pix - 1u);
              diag += 1.0f;
            };
          };
          $if(y + 1u < height) {
            $if(!is_empty_bg(pix + width)) {
              rhs += gdpt_read_rgb3(I_buf, pix + width) - gdpt_read_rgb3(Gy_avg, pix);
              diag += 1.0f;
            };
          };
          $if(y > 0u) {
            $if(!is_empty_bg(pix - width)) {
              rhs += gdpt_read_rgb3(I_buf, pix - width) + gdpt_read_rgb3(Gy_avg, pix - width);
              diag += 1.0f;
            };
          };
          const Float3 I_old = gdpt_read_rgb3(I_buf, pix);
          const Float3 I_gs = rhs / max(diag, 1.0e-12f);
          const Float3 I_new = (1.0f - omega) * I_old + omega * I_gs;
          // Strictly unbiased L2: sanitize NaN/Inf only, do NOT clamp negative values.
          gdpt_write_rgb3(I_buf, pix, select(I_old, I_new, bidir::is_finite3(I_new)));
        };
      };
    };
    k.function()->set_name("gdpt_poisson_l2_rbsor");
    _l2_rbsor_k = device.compile(k, opt);
  }

  {
    Kernel2D k = [bx, by](BufferFloat I_buf,
                          BufferFloat P_avg,
                          BufferFloat Gx_avg,
                          BufferFloat Gy_avg,
                          BufferFloat wp_buf,
                          BufferFloat wx_buf,
                          BufferFloat wy_buf,
                          BufferFloat accum_transparency,
                          UInt width,
                          UInt height,
                          Float alpha,
                          Float eps2,
                          Float full_trans_thresh) noexcept {
      set_block_size(bx, by);
      const UInt x = dispatch_x();
      const UInt y = dispatch_y();
      const auto is_empty_bg = [&](UInt idx) noexcept -> Bool {
        return (accum_transparency.read(idx) >= full_trans_thresh) &
               bidir::is_black(gdpt_read_rgb3(P_avg, idx));
      };
      $if((x < width) & (y < height)) {
        const UInt pix = y * width + x;
        $if(is_empty_bg(pix)) {
          wp_buf.write(pix, 0.0f);
          wx_buf.write(pix, 0.0f);
          wy_buf.write(pix, 0.0f);
        }
        $else {
          const Float3 I_c = gdpt_read_rgb3(I_buf, pix);
          const Float3 dp = I_c - gdpt_read_rgb3(P_avg, pix);
          wp_buf.write(pix, alpha * rsqrt(dot(dp, dp) + eps2));
          Float wx_val = 0.0f;
          $if(x + 1u < width) {
            $if(!is_empty_bg(pix + 1u)) {
              const Float3 dx = (gdpt_read_rgb3(I_buf, pix + 1u) - I_c) - gdpt_read_rgb3(Gx_avg, pix);
              wx_val = rsqrt(dot(dx, dx) + eps2);
            };
          };
          wx_buf.write(pix, wx_val);
          Float wy_val = 0.0f;
          $if(y + 1u < height) {
            $if(!is_empty_bg(pix + width)) {
              const Float3 dy = (gdpt_read_rgb3(I_buf, pix + width) - I_c) - gdpt_read_rgb3(Gy_avg, pix);
              wy_val = rsqrt(dot(dy, dy) + eps2);
            };
          };
          wy_buf.write(pix, wy_val);
        };
      };
    };
    k.function()->set_name("gdpt_poisson_l1_weights");
    _l1_weights_k = device.compile(k, opt);
  }

  {
    Kernel2D k = [bx, by](BufferFloat I_buf,
                          BufferFloat P_avg,
                          BufferFloat Gx_avg,
                          BufferFloat Gy_avg,
                          BufferFloat wp_buf,
                          BufferFloat wx_buf,
                          BufferFloat wy_buf,
                          BufferFloat accum_transparency,
                          UInt width,
                          UInt height,
                          Float omega,
                          Float full_trans_thresh,
                          UInt parity) noexcept {
      set_block_size(bx, by);
      const UInt x = dispatch_x();
      const UInt y = dispatch_y();
      const auto is_empty_bg = [&](UInt idx) noexcept -> Bool {
        return (accum_transparency.read(idx) >= full_trans_thresh) &
               bidir::is_black(gdpt_read_rgb3(P_avg, idx));
      };
      $if((x < width) & (y < height) & (((x + y) & 1u) == parity)) {
        const UInt pix = y * width + x;
        $if(!is_empty_bg(pix)) {
          const Float wp = wp_buf.read(pix);
          Float3 rhs = gdpt_read_rgb3(P_avg, pix) * wp;
          Float diag = wp;
          $if(x + 1u < width) {
            $if(!is_empty_bg(pix + 1u)) {
              const Float w = wx_buf.read(pix);
              rhs += w * (gdpt_read_rgb3(I_buf, pix + 1u) - gdpt_read_rgb3(Gx_avg, pix));
              diag += w;
            };
          };
          $if(x > 0u) {
            $if(!is_empty_bg(pix - 1u)) {
              const Float w = wx_buf.read(pix - 1u);
              rhs += w * (gdpt_read_rgb3(I_buf, pix - 1u) + gdpt_read_rgb3(Gx_avg, pix - 1u));
              diag += w;
            };
          };
          $if(y + 1u < height) {
            $if(!is_empty_bg(pix + width)) {
              const Float w = wy_buf.read(pix);
              rhs += w * (gdpt_read_rgb3(I_buf, pix + width) - gdpt_read_rgb3(Gy_avg, pix));
              diag += w;
            };
          };
          $if(y > 0u) {
            $if(!is_empty_bg(pix - width)) {
              const Float w = wy_buf.read(pix - width);
              rhs += w * (gdpt_read_rgb3(I_buf, pix - width) + gdpt_read_rgb3(Gy_avg, pix - width));
              diag += w;
            };
          };
          const Float3 I_old = gdpt_read_rgb3(I_buf, pix);
          const Float3 I_gs = rhs / max(diag, 1.0e-12f);
          const Float3 I_new = (1.0f - omega) * I_old + omega * I_gs;
          gdpt_write_rgb3(I_buf, pix, select(I_old, I_new, bidir::is_finite3(I_new)));
        };
      };
    };
    k.function()->set_name("gdpt_poisson_l1_rbsor");
    _l1_rbsor_k = device.compile(k, opt);
  }

  {
    Kernel1D k = [block1d](BufferFloat I_buf,
                           BufferFloat accum_transparency,
                           BufferFloat4 combined,
                           BufferUInt sample_count,
                           UInt pixel_count,
                           UInt total_samples) noexcept {
      set_block_size(block1d);
      const UInt pix = dispatch_x();
      $if(pix < pixel_count) {
        const Float3 I_rgb = gdpt_read_rgb3(I_buf, pix);
        const Float s_f = cast<float>(total_samples);
        const Float trans_sum = clamp(accum_transparency.read(pix), 0.0f, s_f);
        combined.write(pix, make_float4(I_rgb * s_f, trans_sum));
        sample_count.write(pix, total_samples);
      };
    };
    k.function()->set_name("gdpt_poisson_write_combined");
    _write_combined_k = device.compile(k, opt);
  }
}

void GdptPoissonSolver::solve(Stream &stream,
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
                              const scene::IntegratorConfig &cfg) {
  const std::uint32_t pixel_count = std::max(width * height, 1u);
  const std::uint32_t samples = std::max(total_samples, 1u);
  const std::uint32_t mode = cfg.gdpt_reconstruct_mode;

  const float inv_samples = 1.0f / static_cast<float>(samples);
  stream << (*_init_avg_k)(accum_primal, accum_gx, accum_gy,
                           storage.image, storage.primal, storage.gx, storage.gy,
                           pixel_count, inv_samples)
                .dispatch(pixel_count);

  const bool run_poisson = (mode == kGdptReconL2) || (mode == kGdptReconL1);
  if (run_poisson) {
    const float s_f = static_cast<float>(samples);
    const float full_trans_thresh =
        std::max(s_f - 1.0e-3f, s_f * (1.0f - 1.0e-5f));
    const float alpha = std::max(cfg.gdpt_alpha, 1.0e-3f);
    const float alpha2 = alpha * alpha;
    const float rho_j = 4.0f / (4.0f + alpha2);
    const float omega = std::clamp(
        2.0f / (1.0f + std::sqrt(std::max(1.0f - rho_j * rho_j, 1.0e-8f))),
        1.0f, 1.92f);
    const std::uint32_t iters = std::max(cfg.gdpt_reconstruct_iters, 1u);
    const std::uint32_t l2_iters = (mode == kGdptReconL1) ? std::min(iters, 60u) : iters;

    for (std::uint32_t it = 0u; it < l2_iters; ++it) {
      stream << (*_l2_rbsor_k)(storage.image, storage.primal, storage.gx, storage.gy,
                               accum_transparency, width, height, alpha2, omega,
                               full_trans_thresh, 0u)
                    .dispatch(width, height);
      stream << (*_l2_rbsor_k)(storage.image, storage.primal, storage.gx, storage.gy,
                               accum_transparency, width, height, alpha2, omega,
                               full_trans_thresh, 1u)
                    .dispatch(width, height);
    }

    if (mode == kGdptReconL1) {
      const float eps = std::max(cfg.gdpt_l1_eps, 1.0e-6f);
      const float eps2 = eps * eps;
      const std::uint32_t n_outer = 8u;
      const std::uint32_t n_inner = std::clamp(iters / n_outer, 10u, 30u);
      const float omega_l1 = 1.5f;
      for (std::uint32_t outer = 0u; outer < n_outer; ++outer) {
        stream << (*_l1_weights_k)(storage.image, storage.primal, storage.gx, storage.gy,
                                   storage.wp, storage.wx, storage.wy,
                                   accum_transparency, width, height, alpha, eps2,
                                   full_trans_thresh)
                      .dispatch(width, height);
        for (std::uint32_t inner = 0u; inner < n_inner; ++inner) {
          stream << (*_l1_rbsor_k)(storage.image, storage.primal, storage.gx, storage.gy,
                                   storage.wp, storage.wx, storage.wy,
                                   accum_transparency, width, height, omega_l1,
                                   full_trans_thresh, 0u)
                        .dispatch(width, height);
          stream << (*_l1_rbsor_k)(storage.image, storage.primal, storage.gx, storage.gy,
                                   storage.wp, storage.wx, storage.wy,
                                   accum_transparency, width, height, omega_l1,
                                   full_trans_thresh, 1u)
                        .dispatch(width, height);
        }
      }
    }
  }

  const Buffer<float> &out_buf =
      (mode == kGdptReconGx) ? storage.gx : ((mode == kGdptReconGy) ? storage.gy : storage.image);
  stream << (*_write_combined_k)(out_buf, accum_transparency, combined, sample_count,
                                  pixel_count, samples)
                .dispatch(pixel_count);
}

} // namespace psycles::render::detail::gdpt
