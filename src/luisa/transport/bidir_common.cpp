#include "bidir_common.h"

#include <algorithm>
#include <cmath>

namespace psycles::luisa_backend::detail::bidir {

void HostAliasTable::build(const std::vector<float> &weights) {
  prob.clear();
  alias.clear();
  pmf.clear();
  total_weight = 0.0;
  const std::size_t n = weights.size();
  if (n == 0u) {
    return;
  }
  double sum = 0.0;
  for (float w : weights) {
    if (w > 0.0f && std::isfinite(w)) {
      sum += static_cast<double>(w);
    }
  }
  if (sum <= 0.0) {
    return;
  }
  total_weight = sum;
  prob.assign(n, 0.0f);
  alias.assign(n, 0u);
  pmf.assign(n, 0.0f);

  std::vector<double> scaled(n, 0.0);
  std::vector<std::uint32_t> small;
  std::vector<std::uint32_t> large;
  small.reserve(n);
  large.reserve(n);
  const double inv_sum = 1.0 / sum;
  for (std::size_t i = 0u; i < n; ++i) {
    const double w = (weights[i] > 0.0f && std::isfinite(weights[i]))
                         ? static_cast<double>(weights[i])
                         : 0.0;
    const double p = w * inv_sum;
    pmf[i] = static_cast<float>(p);
    scaled[i] = p * static_cast<double>(n);
    if (scaled[i] < 1.0) {
      small.push_back(static_cast<std::uint32_t>(i));
    } else {
      large.push_back(static_cast<std::uint32_t>(i));
    }
  }
  while (!small.empty() && !large.empty()) {
    const auto l = small.back();
    small.pop_back();
    const auto g = large.back();
    large.pop_back();
    prob[l] = static_cast<float>(scaled[l]);
    alias[l] = g;
    scaled[g] = (scaled[g] + scaled[l]) - 1.0;
    if (scaled[g] < 1.0) {
      small.push_back(g);
    } else {
      large.push_back(g);
    }
  }
  for (auto g : large) {
    prob[g] = 1.0f;
    alias[g] = g;
  }
  for (auto l : small) {
    prob[l] = 1.0f;
    alias[l] = l;
  }
}

std::uint32_t HostAliasTable::sample_host(float u, float *out_pmf) const noexcept {
  if (prob.empty()) {
    if (out_pmf) {
      *out_pmf = 0.0f;
    }
    return 0u;
  }
  const float clamped = std::clamp(u, 0.0f, 0.99999994f);
  const float scaled = clamped * static_cast<float>(prob.size());
  const std::uint32_t i = std::min(
      static_cast<std::uint32_t>(scaled),
      static_cast<std::uint32_t>(prob.size() - 1u));
  const float frac = scaled - static_cast<float>(i);
  const std::uint32_t picked = (frac < prob[i]) ? i : alias[i];
  if (out_pmf) {
    *out_pmf = pmf[picked];
  }
  return picked;
}

void BidirSplatFilm::initialize(Device &device,
                                std::uint32_t pixel_count,
                                bool enable_shader_cache) {
  _pixel_count = std::max(pixel_count, 1u);
  if (!_splat_rgb || _splat_rgb.size() < static_cast<std::size_t>(_pixel_count) * 3u) {
    _splat_rgb = device.create_buffer<float>(static_cast<std::size_t>(_pixel_count) * 3u);
  }
  const ShaderOption opt{.enable_cache = enable_shader_cache};
  if (!_clear_shader) {
    Kernel1D clear_k = [](BufferFloat splat, UInt n) noexcept {
      set_block_size(256u);
      const UInt i = dispatch_x();
      $if(i < n) {
        splat.write(i, 0.0f);
      };
    };
    _clear_shader = device.compile(clear_k, opt);
  }
  if (!_resolve_shader) {
    Kernel1D resolve_k = [](BufferFloat splat,
                            BufferFloat4 combined,
                            BufferUInt sample_count,
                            UInt px_count,
                            UInt samples,
                            Float splat_scale,
                            UInt add_count) noexcept {
      set_block_size(256u);
      const UInt i = dispatch_x();
      $if(i < px_count) {
        const UInt base = i * 3u;
        const Float3 s = make_float3(splat.read(base + 0u),
                                     splat.read(base + 1u),
                                     splat.read(base + 2u)) * splat_scale;
        Float4 c = combined.read(i);
        c.x += select(0.0f, s.x, !isnan(s.x) & !isinf(s.x));
        c.y += select(0.0f, s.y, !isnan(s.y) & !isinf(s.y));
        c.z += select(0.0f, s.z, !isnan(s.z) & !isinf(s.z));
        $if(add_count != 0u) {
          c.w += cast<float>(samples);
          sample_count.write(i, sample_count.read(i) + samples);
        };
        combined.write(i, c);
      };
    };
    _resolve_shader = device.compile(resolve_k, opt);
  }
}

void BidirSplatFilm::clear(Stream &stream) {
  const std::uint32_t total = _pixel_count * 3u;
  stream << _clear_shader(_splat_rgb, total).dispatch(total);
}

void BidirSplatFilm::add_to_combined(Stream &stream,
                                     BufferView<luisa::float4> combined,
                                     BufferView<luisa::uint> sample_count,
                                     std::uint32_t pixel_count,
                                     std::uint32_t samples,
                                     float splat_scale,
                                     bool also_add_sample_count) {
  stream << _resolve_shader(_splat_rgb, combined, sample_count,
                            pixel_count, samples, splat_scale,
                            also_add_sample_count ? 1u : 0u)
                .dispatch(pixel_count);
}

} // namespace psycles::luisa_backend::detail::bidir
