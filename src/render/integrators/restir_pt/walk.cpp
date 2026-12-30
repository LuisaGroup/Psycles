#include "walk.h"

#include "buffers.h"
#include "candidates.h"
#include "../transport/ris/init.h"
#include "../../schedule/host_profiler_hook.h"

#include <algorithm>
#include <chrono>

namespace psycles::render::detail::restir_pt {

double SampleCommands::stamp() {
  batch.flush();
  stream << luisa::compute::synchronize();
  return std::chrono::duration<double, std::milli>(
             std::chrono::steady_clock::now().time_since_epoch())
      .count();
}

void CandidateWalk::generate(SampleCommands &commands, CandidateBuffers &b, std::uint32_t pass_id) {
  auto &batch = commands.batch;
  const auto pixel_count = shape.pixels;
  const auto max_depth = std::min(parameters.max_bounces, ris::kRestirMaxDepth);
  const auto start = commands.profile ? commands.stamp() : 0.0;
  [[maybe_unused]] auto zone = detail::host_profile_zone("psycles.restir_pt.init");
  // One logical path per pixel. The scheduler owns continuations and
  // visibility. Reuse can only consume the completed reservoirs.
  batch.flush();
  shading.program.dispatch(
      commands.stream, pixel_count,
      b.primary.ng_depth, b.primary.prefix, b.primary.ns_scale,
      b.primary.alb, b.primary.wi_bu, b.primary.ip_bv,
      b.primary.fb, b.current.m_pair, b.direct_emit, b.pass_transparency,
      b.di_em_fw, b.di_em_geom, b.current.gi_fw, b.current.gi_geom,
      b.gi_init_wsum, b.gi_init_rng, b.rc_meta, b.rc_meta_valid, b.rc_sum_F, b.rc_sum_Ltail,
      b.current.di_fw, b.current.di_geom, b.current.x2_nee,
      filter_table, has_filter ? 1u : 0u, cam_params, cam_wdiv.mul, cam_wdiv.shift,
      pixel_count, parameters, max_depth, pass_id,
      ris::r2_offset(pass_id), tau_r, d_min);
  const double tf0 = commands.profile ? commands.stamp() : 0.0;
  batch.push((*aux.init_finalize_k)(b.current.di_fw, b.current.di_geom, b.di_em_fw, b.di_em_geom,
                                    b.current.gi_fw, b.current.gi_geom, b.gi_init_wsum, b.gi_init_rng, b.current.m_pair,
                                    b.rc_meta, b.rc_meta_valid, b.rc_sum_F, b.rc_sum_Ltail,
                                    b.current.x2_nee, pixel_count, pass_id, layout)
                 .dispatch(pixel_count));
  batch.flush();
  const double tf1 = commands.profile ? commands.stamp() : 0.0;
  if (commands.profile) {
    timings.finalize += tf1 - tf0;
    timings.walk += tf0 - start;
    timings.total += tf1 - start;
  }
}

} // namespace psycles::render::detail::restir_pt
