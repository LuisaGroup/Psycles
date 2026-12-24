#include "../src/render/integrators/gdpt/buffers.h"
#include "../src/render/schedule/memory/render_memory.h"

#include <luisa/runtime/context.h>

#include <iostream>
#include <stdexcept>

namespace {
namespace render = psycles::render;
namespace impl = render::detail;
namespace gdpt = impl::gdpt;
using luisa::compute::Device;
using psycles::scene::IntegratorConfig;
using render::PathScheduler;
using render::RenderMemoryRequest;

void require(bool ok, const char *what) {
  if (!ok) { throw std::runtime_error{what}; }
}

void check_gdpt(Device &device) {
  constexpr auto staged = PathScheduler::wavefront_staged;
  IntegratorConfig cfg{.plugin_name = "gdpt", .gdpt_reconstruct_mode = gdpt::kGdptReconL2};
  const RenderMemoryRequest a{device, cfg, 13u, staged, 2u, 4u, false};
  const auto first = gdpt::Shape::for_render(a);
  const auto cold = impl::plan_integrator_memory(a);
  constexpr std::uint64_t rgb_bytes = 13u * 3u * sizeof(float);
  require(!impl::uses_wavefront_frames(a), "GDPT charged for shared frames");
  require(first.base() == 26u && first.shifts() == 104u && first.stride() == 5u &&
              first.base_shadows() == 26u && first.gradient_shadows() == 208u, "GDPT lane counts");
  require(!cold.current && cold.peak() == cold.retained && cold.additional >= 7u * rgb_bytes,
          "GDPT cold allocation");
  gdpt::Buffers storage;
  require(storage.reserve(device, first), "GDPT first allocation");
  const auto warm = storage.plan(first);
  require(warm.current == cold.retained && !warm.additional && !storage.reconstruction.wp,
          "GDPT live bytes or unexpected L1 weights");
  if (first.scalar) {
    require(warm.current == 7u * rgb_bytes && !storage.base_walks && !storage.closest.active_a,
            "scalar GDPT reserved GPU queues");
  } else {
    require(storage.base_recs.size() == 130u && storage.base_sss_nee_rgb.size() == 3u &&
                storage.closest.trace_hits.size() == first.shifts() &&
                storage.grad_shadows.size() == first.gradient_shadows(), "GDPT queue sizes");
  }

  cfg.gdpt_reconstruct_mode = gdpt::kGdptReconL1;
  const auto l1 = gdpt::Shape::for_render(a);
  require(storage.plan(l1).additional == rgb_bytes, "GDPT L1 weight delta");
  require(!storage.reserve(device, l1), "enabling L1 discarded the film");
  const RenderMemoryRequest b{device, cfg, 17u, staged, 4u, 6u, true};
  const auto large = gdpt::Shape::for_render(b);
  const auto grow = storage.plan(large);
  require(large.base_shadows() == 136u && large.gradient_shadows() == 816u &&
              grow.current == cold.retained + rgb_bytes && grow.additional &&
              grow.retained == impl::plan_integrator_memory(b).peak(), "GDPT growth budget");
  require(storage.reserve(device, large), "GDPT growth");
  require(storage.reconstruction.wp.size() == 17u &&
              (large.scalar || (storage.base_sss_items.size() == 68u &&
                                storage.shift_sss_items.size() == 272u &&
                                storage.base_sss_nee_rgb.size() == 68u * 7u * 3u)),
          "GDPT L1 and subsurface storage");
  const auto shrink = storage.plan(first);
  require(shrink.current == grow.retained && !shrink.additional &&
              shrink.current == shrink.retained && !storage.reserve(device, first),
          "GDPT shrink must keep existing capacity");
  const auto progressive = gdpt::Shape::for_render({device, cfg, 7u, staged});
  require(progressive.base() == gdpt::Shape::lane_limit && progressive.depth == gdpt::kGdptMaxDepth,
          "unknown sample count or depth must cover a complete wave");
  std::cout << "GDPT cold=" << cold.peak() << " growth peak=" << grow.peak()
            << " retained=" << shrink.retained << '\n';
}

} // namespace

int main(int argc, char **argv) try {
  luisa::compute::Context context{argv[0]};
  auto device = context.create_device(argc > 1 ? argv[1] : "fallback");
  check_gdpt(device);
  return 0;
} catch (const std::exception &e) {
  std::cerr << e.what() << '\n';
  return 1;
}
