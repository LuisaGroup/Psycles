#include "walk.h"

#include "buffers.h"
#include "candidates.h"
#include "../transport/ris/init.h"
#include "../../schedule/coro/wavefront_step.h"
#include "../../schedule/host_profiler_hook.h"

#include <algorithm>
#include <chrono>
#include <utility>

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
  const auto max_depth = shape.depth;
  const auto deep_cap = static_cast<std::uint32_t>(shape.deep());
  const auto di_cap = static_cast<std::uint32_t>(shape.direct());
  const auto init_gs = is_cpu ? pixel_count : std::min(pixel_count, 65536u);
  const auto deep_disp = is_cpu ? deep_cap : std::min(deep_cap, 131072u);
  const auto di_disp = is_cpu ? di_cap : std::min(di_cap, 131072u);
  const double t0 = commands.profile ? commands.stamp() : 0.0;
  [[maybe_unused]] auto zone = detail::host_profile_zone("psycles.restir_pt.init");
  batch.push((*aux.init_cam_k)(b.closest.active_a, b.closest.trace_rays,
                               b.current.di_fw, b.di_em_fw, b.current.gi_fw, b.current.m_pair, b.primary.fb,
                               b.gi_init_wsum, b.gi_init_rng, b.rc_meta_valid, b.rc_sum_F, b.rc_sum_Ltail,
                               b.current.x2_nee, b.direct_emit, b.counters,
                               filter_table, has_filter ? 1u : 0u,
                               parameters, cam_params, pixel_count, pass_id,
                               cam_wdiv.mul, cam_wdiv.shift)
                .dispatch(pixel_count));
  const double t_cam = commands.profile ? commands.stamp() : 0.0;
  if (commands.profile) timings.camera += t_cam - t0;

  // Primary trace, then the initial direct-light reservoir.
  batch.push((*aux.trace_closest_gs_k)(
                 b.closest.trace_rays, b.closest.trace_hits, b.counters, 0u, bidir::kInvalidId, pixel_count)
                 .dispatch(pixel_count));
  const double t_tr1 = commands.profile ? commands.stamp() : 0.0;
  if (commands.profile) timings.primary_trace += t_tr1 - t_cam;

  batch.push((*shading.primary)(b.closest.trace_rays, b.closest.trace_hits, b.init_walks,
                                b.primary.ng_depth, b.primary.p_flags, b.primary.ns_scale,
                                b.primary.alb, b.primary.beta, b.primary.wi_bu, b.primary.ip_bv,
                                b.primary.fb, b.current.m_pair, b.direct_emit, b.closest.active_b, b.trace_rays_b,
                                b.init_di_rays, b.init_di_fw_pl, b.init_di_geom_pl,
                                b.counters, pixel_count,
                                parameters, max_depth, pass_id, tau_r)
                 .dispatch(pixel_count));
  std::swap(b.closest.trace_rays, b.trace_rays_b);
  const double t_pr1 = commands.profile ? commands.stamp() : 0.0;
  if (commands.profile) timings.primary_shade += t_pr1 - t_tr1;

  batch.push((*aux.init_di_vis_k)(b.init_di_rays, b.init_di_fw_pl, b.init_di_geom_pl,
                                  b.counters, 2u, di_cap,
                                  b.direct_emit, b.current.di_fw, b.current.di_geom)
                 .dispatch(di_disp));
  batch.flush(); // end of init primary+vis batch
  if (commands.profile) timings.primary_visibility += commands.stamp() - t_pr1;

  if (shading.program) {
    const double start = commands.profile ? commands.stamp() : 0.0;
    shading.program->dispatch(
        commands.stream, pixel_count, b.init_walks, b.closest.active_b, b.closest.trace_rays,
        b.primary.ng_depth, b.primary.p_flags, b.primary.ns_scale,
        b.primary.alb, b.primary.beta, b.primary.wi_bu, b.primary.ip_bv,
        b.primary.fb, b.current.m_pair, b.direct_emit, b.di_em_fw, b.di_em_geom,
        b.current.gi_fw, b.current.gi_geom, b.gi_init_wsum, b.gi_init_rng,
        b.rc_meta, b.rc_meta_valid, b.rc_sum_F, b.rc_sum_Ltail,
        b.init_deep_rays, b.init_deep_payloads,
        b.init_delayed_di_rays, b.init_delayed_di_fw_pl, b.init_delayed_di_geom_pl,
        b.counters, pixel_count, deep_cap, di_cap, parameters, max_depth, pass_id, tau_r, d_min);
    if (commands.profile) { timings.walk += commands.stamp() - start; }
  } else {
    // The primary shader wrote B. Indirect candidates resume there and
    // trace_closest clears the opposite counter in the same dispatch.
    const scheduler::WavefrontRange indirect{
        .first_depth = 2u, .end_depth = max_depth + 2u, .completed = 1u};
    scheduler::record_wavefront_steps(b.closest.active_a, b.closest.active_b, indirect,
                                       [&](std::uint32_t d, auto queues) {
      auto [in_act, out_act, in_off, out_off] = queues;
      const double td0 = commands.profile ? commands.stamp() : 0.0;
      batch.push((*aux.trace_closest_gs_k)(
                     b.closest.trace_rays, b.closest.trace_hits, b.counters, in_off, out_off, pixel_count)
                     .dispatch(init_gs));
      const double td1 = commands.profile ? commands.stamp() : 0.0;
      if (commands.profile) timings.indirect_trace += td1 - td0;

      // Smooth visibility updates the live GI reservoir. Resolve it before
      // the next bounce. Delayed DI and deep visibility can wait until drain.
      const bool run_smooth_vis = d <= max_depth;
      if (run_smooth_vis) {
        batch.flush(); // Order the counter clear after prior dispatches.
        clear_counts(commands.stream, b.counters.view(2u, 1u), 1u);
      }

      batch.push((*shading.indirect)(b.init_walks, in_act, b.closest.trace_hits,
                                     b.primary.ng_depth, b.primary.p_flags, b.primary.ns_scale,
                                     b.primary.alb, b.primary.beta, b.primary.wi_bu, b.primary.ip_bv,
                                     b.primary.fb, b.current.m_pair, b.direct_emit, b.di_em_fw, b.di_em_geom,
                                     b.current.gi_fw, b.current.gi_geom, b.gi_init_wsum, b.gi_init_rng,
                                     b.rc_meta, b.rc_meta_valid, b.rc_sum_F, b.rc_sum_Ltail,
                                     out_act, b.closest.trace_rays,
                                     b.init_deep_rays, b.init_deep_payloads,
                                     b.init_smooth_rays, b.init_smooth_payloads,
                                     b.init_delayed_di_rays, b.init_delayed_di_fw_pl, b.init_delayed_di_geom_pl,
                                     b.counters,
                                     in_off, out_off, pixel_count, deep_cap, di_cap,
                                     parameters, d, max_depth, pass_id, tau_r, d_min)
                     .dispatch(init_gs));
      const double td2 = commands.profile ? commands.stamp() : 0.0;
      if (commands.profile) timings.indirect_shade += td2 - td1;

      if (run_smooth_vis) {
        batch.push((*aux.init_deep_vis_k)(b.init_smooth_rays, b.init_smooth_payloads,
                                          b.counters, 2u, pixel_count,
                                          b.direct_emit, b.current.gi_fw, b.current.gi_geom, b.gi_init_wsum, b.gi_init_rng,
                                          b.rc_sum_F, b.rc_sum_Ltail, b.current.x2_nee)
                       .dispatch(init_gs));
        batch.flush(); // one submit per indirect bounce
        if (commands.profile) timings.indirect_visibility += commands.stamp() - td2;
      } else {
        batch.flush();
      }
    });
  }

  // Drain reconnected and delayed direct visibility after all bounces.
  const double tvd0 = commands.profile ? commands.stamp() : 0.0;
  if (max_depth >= 2u) {
    batch.push((*aux.init_deep_vis_k)(b.init_deep_rays, b.init_deep_payloads,
                                      b.counters, 3u, deep_cap,
                                      b.direct_emit, b.current.gi_fw, b.current.gi_geom, b.gi_init_wsum, b.gi_init_rng,
                                      b.rc_sum_F, b.rc_sum_Ltail, b.current.x2_nee)
                   .dispatch(deep_disp));
    if (has_non_lambertian) {
      batch.push((*aux.init_di_vis_k)(b.init_delayed_di_rays, b.init_delayed_di_fw_pl, b.init_delayed_di_geom_pl,
                                      b.counters, 4u, di_cap,
                                      b.direct_emit, b.current.di_fw, b.current.di_geom)
                     .dispatch(di_disp));
    }
  }
  batch.flush();
  const double tvd1 = commands.profile ? commands.stamp() : 0.0;
  if (commands.profile) timings.indirect_visibility += tvd1 - tvd0;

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
    timings.total += tf1 - t0;
  }
}

} // namespace psycles::render::detail::restir_pt
