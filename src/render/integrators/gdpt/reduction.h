// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "buffers.h"

namespace psycles::render::detail::gdpt {

// Walks publish one complete sample per lane. Fold planes by absolute sample
// order and gather both endpoints of each signed edge with a single writer.
// A change of frame capacity or batch size must not regroup the L1 inputs.
class SampleReduction {
public:
  void compile(Device &device, bool cache) {
    Kernel1D fold = [](BufferFloat primal, BufferFloat gx, BufferFloat gy, BufferFloat alpha,
                       BufferFloat radiance, BufferFloat gradients, BufferFloat transparency,
                       UInt first_pixel, UInt count, UInt lanes, UInt width) noexcept {
      const UInt i = dispatch_x();
      $if(i >= count) { $return(); };
      const UInt p = first_pixel + i;
      const UInt x = p % width;
      Float3 color = gdpt_read_rgb3(primal, p);
      Float transparency_sum = alpha.read(p);
      Float3 dx = gdpt_read_rgb3(gx, p);
      Float3 dy = gdpt_read_rgb3(gy, p);

      auto edge = [&](UInt lane, luisa::uint direction) {
        return gdpt_read_rgb3(gradients, lane * kGdptNeighborCount + direction);
      };
      UInt lane = i;
      $while(lane < lanes) {
        color += gdpt_read_rgb3(radiance, lane);
        transparency_sum += transparency.read(lane);
        dx += edge(lane, 0u);
        dy += edge(lane, 2u);
        $if((x + 1u < width) & (i + 1u < count)) { dx -= edge(lane + 1u, 1u); };
        $if(i + width < count) { dy -= edge(lane + width, 3u); };
        lane += count;
      };
      gdpt_write_rgb3(primal, p, color);
      alpha.write(p, transparency_sum);
      gdpt_write_rgb3(gx, p, dx);
      gdpt_write_rgb3(gy, p, dy);

      // A partial wave is a single contiguous span of one plane. Its left
      // and upper neighbors outside the span ran in an earlier dispatch.
      $if((i == 0u) & (x != 0u)) {
        gdpt_write_rgb3(gx, p - 1u, gdpt_read_rgb3(gx, p - 1u) - edge(i, 1u));
      };
      $if((i < width) & (p >= width)) {
        gdpt_write_rgb3(gy, p - width, gdpt_read_rgb3(gy, p - width) - edge(i, 3u));
      };
    };
    _fold = device.compile(fold, ShaderOption{.enable_cache = cache});
  }

  void dispatch(Stream &stream, const Buffers &b, scheduler::SampleWaves::Wave wave,
                std::uint32_t width) const {
    stream << _fold(b.primal, b.gx, b.gy, b.transparency,
                    b.radiance, b.gradients, b.sample_transparency,
                    wave.first_pixel, wave.pixel_count, wave.lanes, width)
                  .dispatch(wave.pixel_count);
  }

private:
  Shader1D<Buffer<float>, Buffer<float>, Buffer<float>, Buffer<float>,
           Buffer<float>, Buffer<float>, Buffer<float>,
           luisa::uint, luisa::uint, luisa::uint, luisa::uint> _fold;
};

} // namespace psycles::render::detail::gdpt
