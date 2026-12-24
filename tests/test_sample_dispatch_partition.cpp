#include "../src/luisa/path_tracer_backend_policy.h"
#include "../src/render/schedule/memory/geometry_residency_plan.h"
#include "../src/luisa/scheduler/scheduler_tiling.h"

#include <array>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <string_view>
#include <vector>

namespace {

constexpr bool check_geometry_credit() {
  using namespace psycles::luisa_backend::detail;
  return host_geometry_enabled(nullptr) && host_geometry_enabled("1") &&
         !host_geometry_enabled("0") && !host_geometry_enabled("") &&
         !host_geometry_enabled("10") &&
         fits_resident_blas(23, 23, 64, 80, 16) &&
         !fits_resident_blas(23, 22, 64, 80, 16) &&
         !fits_resident_blas(23, 23, 64, 79, 16) &&
         !fits_resident_blas(0, 0, 0, 0, 1) &&
         !fits_resident_blas(0, 0, UINT64_MAX, UINT64_MAX, 1);
}
static_assert(check_geometry_credit());

// Placement is independent of array order. Preserve equal-size groups,
// account for local tables, and decline activation on insufficient memory.
constexpr bool check_geometry_residency_plan() {
  using psycles::luisa_backend::detail::plan_geometry_residency;
  constexpr std::uint64_t m = 1u << 20;
  constexpr std::array sizes{80*m, 160*m, 2*m, 80*m, 64*m};
  const auto adaptive = plan_geometry_residency(sizes, 200*m, 70*m, 512*m, true);
  const auto standard = plan_geometry_residency(sizes, 200*m, 70*m, 512*m, false);
  const auto tight = plan_geometry_residency(sizes, 200*m, 12*m, 512*m, true);
  return adaptive.host_threshold == 80*m && adaptive.mapped_bytes == 320*m &&
         adaptive.local_bytes == 66*m && standard.mapped_bytes == 384*m &&
         tight.host_threshold == 64*m && tight.local_bytes == 2*m &&
         !plan_geometry_residency(sizes, 0, 70*m, 512*m, true).host_threshold &&
         !plan_geometry_residency(sizes, 200*m, 70*m, 200*m, true).host_threshold &&
         !plan_geometry_residency(sizes, 390*m, 70*m, 512*m, true).host_threshold;
}
static_assert(check_geometry_residency_plan());
constexpr bool check_intersection_residency() {
  using namespace psycles::luisa_backend::detail;
  constexpr std::uint64_t m = 1u << 20;
  constexpr std::array tables{96*m, 4*m};
  const auto tight = plan_geometry_access(tables, 96*m, 96*m, 100*m - 1, 256*m, false, true);
  const auto shortfall = plan_geometry_access(tables, 96*m, 96*m + 1, 100*m, 256*m, true, true);
  const auto equal = plan_geometry_access(tables, 96*m, 96*m, 100*m, 256*m, false, true);
  const auto priority = plan_geometry_access(std::array{96*m, 64*m, 4*m}, 128*m,
                                             160*m, 132*m, 320*m, true, true);
  return !tight.keep_candidate_local && tight.placement.local_bytes == 4*m &&
         !shortfall.keep_candidate_local && shortfall.placement.mapped_bytes == 192*m &&
         equal.keep_candidate_local && equal.placement.local_bytes == 100*m &&
         equal.placement.mapped_bytes == 96*m && priority.keep_candidate_local &&
         priority.placement.mapped_bytes == 160*m && priority.placement.local_bytes == 132*m &&
         !plan_geometry_access(tables, 96*m, 0, 100*m, 256*m, true, true).placement.host_threshold;
}
static_assert(check_intersection_residency());
constexpr bool check_small_table_fallback() {
  using psycles::luisa_backend::detail::plan_scene_access;
  constexpr std::uint64_t m = 1u << 20;
  constexpr std::array tables{192*m, 12*m, 12*m, 2*m, std::uint64_t{0}};
  const auto all = plan_scene_access(tables, 96*m, 180*m, 0, 314*m, true, true);
  const auto tight = plan_scene_access(tables, 96*m, 180*m, 10*m, 312*m, true, true);
  const auto limited = plan_scene_access(tables, 96*m, 180*m, 10*m, 311*m, true, true);
  const auto fits = plan_scene_access(tables, 96*m, 0, 314*m, 400*m, true, true);
  return all.placement.local_bytes == 0 && all.placement.mapped_bytes == 314*m &&
         all.placement.host_threshold == 2*m && !all.keep_candidate_local &&
         tight.placement.host_threshold == 12*m && tight.placement.local_bytes == 2*m &&
         !limited.placement.host_threshold && !fits.placement.host_threshold;
}
static_assert(check_small_table_fallback());
constexpr bool check_split_table_placement() {
  using psycles::luisa_backend::detail::plan_scene_access;
  constexpr std::uint64_t m = 1u << 20;
  const std::array mixed{500*m, 400*m, 200*m};
  const auto smaller = plan_scene_access(mixed, 0, 0, 700*m, 400*m, true, true);
  const std::array ties{80*m, 80*m};
  const auto split = plan_scene_access(ties, 80*m, 0, 160*m, 80*m, true, true);
  const auto impossible = plan_scene_access(ties, 80*m, 0, 160*m, 80*m-1, true, true);
  const std::array compact{400*m, 72*m, 64*m};
  const auto credit = plan_scene_access(compact, 96*m, 136*m, 562*m, 145*m, true, true);
  // Preserve the fast path and its explicit exception for intersection data.
  const std::array typical{96*m, 4*m};
  const auto fast = plan_scene_access(typical, 96*m, 96*m, 100*m, 256*m, true, true);
  return smaller.placement.mapped_bytes == 400*m && smaller.placement.local_bytes == 700*m &&
         smaller.mapped_tables(mixed, 0) == 2u && split.mapped_tables(ties, 80*m) == 1u &&
         split.keep_candidate_local && impossible.mapped_tables(ties, 80*m) == 0u &&
         credit.placement.mapped_bytes == 136*m && credit.mapped_tables(compact, 96*m) == 6u &&
         fast.placement.host_threshold && fast.mapped_tables(typical, 96*m) == 1u;
}
static_assert(check_split_table_placement());
constexpr bool check_intersection_table_pressure() {
  using psycles::luisa_backend::detail::plan_scene_access;
  constexpr std::uint64_t m = 1u << 20;
  constexpr std::array post{320*m, 16*m, 4*m};
  constexpr auto keys = 96*m;
  const auto choose = [&](std::uint64_t debt, std::uint64_t local, bool prefer = true) {
    return plan_scene_access(post, keys, debt, local, 416*m, true, prefer);
  };
  const auto exact = choose(320*m, 100*m);
  const auto credit = choose(400*m, 100*m);
  const auto disabled = choose(320*m, 100*m, false);
  const auto too_small = choose(0, keys - 1);
  constexpr std::array small{24*m, 2*m};
  const auto tiny = plan_scene_access(small, 32*m, 0, 34*m, 50*m, true, true);
  return exact.keep_candidate_local && exact.mapped_tables(post, keys) == 3u &&
         exact.placement.local_bytes == 100*m && exact.placement.mapped_bytes == 336*m &&
         credit.mapped_tables(post, keys) == 9u && credit.placement.mapped_bytes == 416*m &&
         disabled.mapped_tables(post, keys) == 9u &&
         (too_small.mapped_tables(post, keys) & 8u) &&
         tiny.mapped_tables(small, 32*m) == 1u && tiny.placement.local_bytes == 34*m;
}
static_assert(check_intersection_table_pressure());
constexpr bool check_film_reserve() {
  using psycles::luisa_backend::detail::post_geometry_reserve;
  constexpr std::uint64_t mib = 1u << 20;
  constexpr auto frames = 1u << 16;
  return post_geometry_reserve(frames, 10 * mib) == post_geometry_reserve(frames) &&
         post_geometry_reserve(frames, 3072 * mib) == 3072 * mib + frames * 3072u &&
         post_geometry_reserve(frames, UINT64_MAX) == UINT64_MAX;
}
static_assert(check_film_reserve());
static_assert(psycles::luisa_backend::detail::post_geometry_reserve(1u << 20u) >
              psycles::luisa_backend::detail::post_geometry_reserve(1u << 19u));

constexpr bool check_wavefront_residency() {
  using namespace psycles::luisa_backend::detail;
  constexpr auto m = std::uint64_t{1u} << 20u;
  constexpr auto frames = 1u << 20u;
  constexpr auto ceiling = post_geometry_reserve(frames);
  constexpr std::array<std::uint64_t, 2> post{640*m, 384*m};
  constexpr auto keys = 128*m;
  // Keep the ordinary mapping decision at the exact capacity requested.
  SceneMemoryBudget b{.available = 4700*m, .host = 1536*m,
                      .incoming_blas = 1024*m, .cache_remaining = 512*m,
                      .blas_deficit = 512*m, .scene_reserve = ceiling};
  const auto manual = plan_scene_memory(post, keys, b, true, true);
  if (manual.frames || manual.scene_reserve != ceiling || manual.local_allowance) {
    return false;
  }
  b.adaptive_frames = frames;
  const auto half = plan_scene_memory(post, keys, b, true, true);
  if (half.frames != frames / 2u || half.scene_reserve != post_geometry_reserve(half.frames) ||
      half.access.placement.mapped_bytes != 640*m || half.local_allowance != 604*m) {
    return false;
  }
  // A local geometry cap must not remove the budget for queued samples.
  b.local_limit = 64*m;
  const auto capped = plan_scene_memory(post, keys, b, true, true);
  if (capped.frames != half.frames || capped.local_allowance != 64*m ||
      capped.access.placement.local_bytes != 0u) { return false; }
  b.local_limit = UINT64_MAX;
  b.available = 8192*m;
  if (plan_scene_memory(post, keys, b, true, true).frames != frames) { return false; }
  // Insufficient host credit. Use the ordinary BLAS cache and pay for
  // the unmapped shading data before sizing the queue.
  b.host = 0u;
  b.available = 6272*m;
  if (plan_scene_memory(post, keys, b, true, true).frames != frames) { return false; }
  --b.available;
  if (plan_scene_memory(post, keys, b, true, true).frames != frames / 2u) { return false; }
  b.available = 0u;
  if (plan_scene_memory(post, keys, b, true, true).frames != (1u << 15u)) { return false; }
  // One large cold table plus a small post-hit table covers the credit.
  // Neither the 64 MiB threshold alone nor reducing concurrency can do so.
  constexpr std::array<std::uint64_t, 2> cold{512*m, 32*m};
  b.host = 544*m;
  b.available = 8192*m;
  b.blas_deficit = 536*m;
  b.cache_remaining = b.incoming_blas - b.blas_deficit;
  const auto complete = plan_scene_memory(cold, keys, b, true, true);
  if (complete.frames != frames || complete.access.placement.mapped_bytes != 544*m ||
      complete.access.mapped_tables(cold, keys) != 3u) { return false; }
  b.available = 0u;
  b.adaptive_frames = 373u;
  b.scene_reserve = post_geometry_reserve(373u, UINT64_MAX);
  const auto small = plan_scene_memory(post, keys, b, true, true);
  return small.frames == 373u && small.scene_reserve == UINT64_MAX;
}
static_assert(check_wavefront_residency());

constexpr bool check_optional_post_hit_headroom() {
  using namespace psycles::luisa_backend::detail;
  constexpr auto mib = std::uint64_t{1} << 20;
  constexpr auto frames = 1u << 18u;
  constexpr std::array<std::uint64_t, 3> post{1024*mib, 512*mib, 96*mib};
  constexpr auto keys = 128*mib;
  SceneMemoryBudget b{.available = 2816*mib, .host = 1536*mib,
                      .incoming_blas = 1024*mib, .cache_remaining = 256*mib,
                      .blas_deficit = 768*mib, .scene_reserve = 1024*mib,
                      .adaptive_frames = frames};
  const auto plan = [&] { return plan_scene_memory(post, keys, b, true, true); };
  const auto prior = plan();
  if (prior.access.mapped_tables(post, keys) != 1u) { return false; }
  b.transient_headroom = 256*mib;
  // The extra shading table should stay mapped on either side of the
  // threshold. The full BLAS set, candidate keys and queue must still fit.
  for (auto headroom : {704ull, 768ull}) {
    b.available = (2048 + headroom)*mib;
    const auto next = plan();
    if (next.frames != frames || next.scene_reserve != b.scene_reserve ||
        next.access.mapped_tables(post, keys) != 3u ||
        next.access.placement.local_bytes != 224*mib ||
        next.access.placement.mapped_bytes != 1536*mib) { return false; }
  }
  // The soft target cannot consume unavailable host credit.
  b.host = 1280*mib;
  if (plan().access.mapped_tables(post, keys) != 1u || plan().frames != frames) {
    return false;
  }
  // Even excess host credit cannot push hot candidate keys out for scratch.
  b.host = 2048*mib;
  b.transient_headroom = 736*mib;
  if (plan().access.mapped_tables(post, keys) != 1u) { return false; }
  // An all-local fit stays all-local. An explicit local limit is not taxed twice.
  b.blas_deficit = 0;
  b.available = 3840*mib;
  if (plan().access.placement.mapped_bytes) { return false; }
  b.local_limit = 768*mib;
  return plan().access.mapped_tables(post, keys) == 1u;
}
static_assert(check_optional_post_hit_headroom());

using psycles::luisa_backend::detail::PixelSampleDispatchPlan;
using psycles::luisa_backend::detail::SchedulerTilePlan;
using psycles::luisa_backend::detail::VspgSampleMilestone;
using psycles::luisa_backend::detail::VspgSampleMilestonePlan;
using psycles::luisa_backend::detail::WavefrontFrameCapacityPlan;
using psycles::luisa_backend::detail::WavefrontPixelOrder;
using psycles::luisa_backend::detail::WavefrontScreenTile;
using psycles::luisa_backend::detail::backend_watchdog_max_pixel_samples;
using psycles::luisa_backend::detail::decode_wavefront_tile_work;
using psycles::luisa_backend::detail::for_each_wavefront_screen_tile;
using psycles::luisa_backend::detail::watchdog_max_pixel_samples_per_dispatch;

void require(bool condition, std::string_view message) {
  if (!condition) {
    std::cerr << "FAILED: " << message << '\n';
    std::exit(EXIT_FAILURE);
  }
}

// Check feasibility against independent whole-array enumeration. Include
// tied sizes and both sides of the standard mapping threshold.
void check_table_budgets() {
  using psycles::luisa_backend::detail::plan_scene_access;
  constexpr std::uint64_t mib = 1ull << 20;
  constexpr std::array<std::uint64_t, 5> arrays{0, 12*mib, 64*mib, 96*mib, 160*mib};
  constexpr auto keys = 96*mib;
  const auto sum = [&](std::uint64_t mask) {
    auto n = (mask & (1u << arrays.size())) ? keys : 0ull;
    for (std::size_t i = 0; i < arrays.size(); ++i) {
      if (mask & (1u << i)) { n += arrays[i]; }
    }
    return n;
  };
  constexpr auto count = 1u << (arrays.size() + 1u);
  const auto total = sum(count - 1u);
  for (std::uint64_t local = 0; local <= total + 8*mib; local += 8*mib) {
    for (std::uint64_t host = 0; host <= total + 8*mib; host += 8*mib) {
      bool possible = false;
      for (auto bits = 0u; bits < count; ++bits) {
        const auto n = sum(bits);
        possible |= n <= host && total - n <= local;
      }
      for (auto debt : {0*mib, 128*mib, 512*mib}) {
        const auto plan = plan_scene_access(arrays, keys, debt, local, host, true, true);
        const auto charged = sum(plan.mapped_tables(arrays, keys));
        require(charged <= host && charged == plan.placement.mapped_bytes &&
                    total - charged == plan.placement.local_bytes,
                "selected tables do not match the charged allocations");
        require((total - charged <= local) == possible,
                "missed a feasible whole-array placement");
      }
    }
  }
}

void require_exact_tile_cover(
    std::uint32_t width, std::uint32_t height, std::uint32_t first,
    std::uint32_t count, std::uint32_t max_pixel_samples,
    const std::vector<psycles::luisa_backend::detail::SchedulerTile> &tiles) {
  require(!tiles.empty(), "valid tile plan produced no tiles");
  std::vector<std::uint32_t> hit_count(
      static_cast<std::size_t>(width) * height * count, 0u);
  for (const auto &t : tiles) {
    require(t.row_count > 0u && t.pixel_count == t.row_count * width &&
                t.first_pixel == t.first_row * width,
            "tile geometry violated complete-row invariant");
    require(t.first_row + t.row_count <= height, "tile exceeded image height");
    require(t.sample_count > 0u && t.sample_first >= first &&
                t.sample_first + t.sample_count <= first + count,
            "tile exceeded sample range");
    const auto work = static_cast<std::uint64_t>(t.pixel_count) * t.sample_count;
    require(work <= static_cast<std::uint64_t>(max_pixel_samples),
            "tile exceeded watchdog bound");
    for (std::uint32_t r = 0u; r < t.row_count; ++r) {
      for (std::uint32_t x = 0u; x < width; ++x) {
        for (std::uint32_t s = 0u; s < t.sample_count; ++s) {
          const auto px = (t.first_row + r) * width + x;
          const auto so = (t.sample_first - first) + s;
          hit_count[static_cast<std::size_t>(so) * width * height + px] += 1u;
        }
      }
    }
  }
  for (const auto h : hit_count) {
    require(h == 1u, "scheduler tiles missed or duplicated a pixel-sample");
  }
}

void require_screen_tile_order(std::uint32_t width, std::uint32_t height,
                               std::uint32_t edge, std::uint32_t first,
                               std::uint32_t samples, bool spp_inner) {
  std::vector<std::uint32_t> emitted;
  std::vector<std::uint32_t> expected;
  for_each_wavefront_screen_tile(width, height, edge, [&](WavefrontScreenTile tile) {
    require(tile.width && tile.height && tile.x + tile.width <= width &&
                tile.y + tile.height <= height, "screen tile exceeded the film window");
    const auto pixels = tile.width * tile.height;
    for (auto lane = 0u; lane < pixels * samples; ++lane) {
      const auto [pixel, offset] = decode_wavefront_tile_work(lane, pixels, samples, spp_inner);
      const auto local_x = pixel % tile.width;
      const auto x = tile.x + ((tile.y / edge) % 2u ? tile.width - 1u - local_x : local_x);
      const auto y = tile.y + pixel / tile.width;
      emitted.push_back(((first + offset) * height + y) * width + x);
    }
  });
  // Construct the desired sequence directly from screen coordinates, including
  // right-to-left traversal and an independent clipped row/column calculation.
  for (auto y0 = 0u; y0 < height; y0 += edge) {
    for (auto x0 = 0u; x0 < width; x0 += edge) {
      auto visit_pixel = [&](auto fn) {
        for (auto y = y0; y < std::min(y0 + edge, height); ++y) {
          for (auto axis = x0; axis < std::min(x0 + edge, width); ++axis) {
            const auto x = (y0 / edge) % 2u ? width - 1u - axis : axis;
            fn(y * width + x);
          }
        }
      };
      auto record = [&](auto pixel, auto sample) { expected.push_back(sample * height * width + pixel); };
      if (spp_inner) {
        visit_pixel([&](auto pixel) {
          for (auto s = first; s < first + samples; ++s) { record(pixel, s); }
        });
      } else {
        for (auto s = first; s < first + samples; ++s) {
          visit_pixel([&](auto pixel) { record(pixel, s); });
        }
      }
    }
  }
  require(emitted == expected, "entry order or pixel/sample identity changed within a drained tile");
  std::sort(emitted.begin(), emitted.end());
  require(emitted.size() == width * height * samples, "incomplete tile work count");
  for (std::uint32_t i = 0u; i < emitted.size(); ++i) {
    require(emitted[i] == first * width * height + i, "missing or duplicated pixel/sample identity");
  }
}

void require_bounded_dispatches() {
  constexpr auto limit = std::numeric_limits<std::uint32_t>::max();
  constexpr auto pixels = 4096u * 2731u;
  std::vector<VspgSampleMilestone> batches{{17u, 1024u, true}, {1041u, 4u, false}};
  auto pending = std::span{batches};
  std::uint64_t total = 0;
  auto first = 17u;
  for (const auto count : {383u, 383u, 258u, 4u}) {
    const auto batch = PixelSampleDispatchPlan::take_batch(pending, pixels);
    require(batch && batch->first == first && batch->count == count,
            "Oversized dispatch lost samples or changed their origin");
    const auto plan = PixelSampleDispatchPlan::make(pixels, batch->count);
    require(plan.has_value(), "Sample slice still exceeds 32-bit work range");
    total += plan->work_count;
    first += batch->count;
    require(batch->filter_volume_guiding == (first == 1041u),
            "Sample split changed a volume guiding boundary");
  }
  require(pending.empty() && total == 1028ull * pixels,
          "Incorrect total dispatch work");

  batches = {{0u, 1u, true}, {limit - 2u, 2u, false}};
  pending = std::span{batches};
  const auto full = PixelSampleDispatchPlan::take_batch(pending, limit);
  require(full && full->count == 1u && full->filter_volume_guiding,
          "A full 32-bit dispatch must remain intact");
  for (const auto sample : {limit - 2u, limit - 1u}) {
    const auto batch = PixelSampleDispatchPlan::take_batch(pending, 1ull << 31u);
    require(batch && batch->first == sample && batch->count == 1u,
            "Split near the sample index limit wrapped");
  }
  require(pending.empty(), "Final sample did not consume the milestone");

  batches = {{173u, 4u, true}, {177u, 2u, false}};
  pending = std::span{batches};
  for (std::uint32_t first = 173u; first < 179u; ++first) {
    const auto plane = PixelSampleDispatchPlan::take_batch(pending, pixels, true);
    require(plane && plane->count == 1u && plane->first == first &&
                plane->filter_volume_guiding == (first == 176u),
            "Per-sample film resolve changed sample identity or the guiding filter schedule");
  }
  require(pending.empty(), "Per-sample planes did not consume the full interval");
  batches = {{0u, 1u, false}};
  pending = std::span{batches};
  require(!PixelSampleDispatchPlan::take_batch(pending, 0u) &&
              !PixelSampleDispatchPlan::take_batch(pending, limit + 1ull) &&
              pending.size() == 1u,
          "Invalid film dimensions accepted");
  batches.front() = {limit, 1u, false};
  require(!PixelSampleDispatchPlan::take_batch(pending, 1u),
          "Invalid half-open sample range accepted");
}

} // namespace

int main() {
  check_table_budgets();
  require_bounded_dispatches();
  require(WavefrontPixelOrder::parse("")->mode == WavefrontPixelOrder::current &&
          WavefrontPixelOrder::parse("plane")->mode == WavefrontPixelOrder::plane &&
          WavefrontPixelOrder::parse("tile-spp")->mode == WavefrontPixelOrder::tile_spp &&
          WavefrontPixelOrder::parse("tile-spp")->edge == 0u &&
          WavefrontPixelOrder::parse("drain:128")->edge == 128u &&
          WavefrontPixelOrder::parse("drain-spp:7")->mode == WavefrontPixelOrder::drain_spp &&
          !WavefrontPixelOrder::parse("drain:0") && !WavefrontPixelOrder::parse("drain:4x") &&
          !WavefrontPixelOrder::parse("drain-spp:4294967296"), "wavefront pixel order parsing failed");
  require_screen_tile_order(139u, 135u, 128u, 17u, 3u, true);
  for (auto width : {1u, 7u, 19u}) {
    for (auto height : {1u, 9u, 13u}) {
      for (auto edge : {1u, 4u, 16u}) {
        for (auto samples : {1u, 2u, 3u, 8u}) {
          for (bool spp_inner : {false, true}) {
            require_screen_tile_order(width, height, edge, 17u, samples, spp_inner);
          }
        }
      }
    }
  }
  require(!WavefrontFrameCapacityPlan::make(0u, 1u) &&
              !WavefrontFrameCapacityPlan::make(1u, 0u),
          "empty wavefront capacity domain was accepted");
  constexpr auto full_capacity =
      WavefrontFrameCapacityPlan::make(640u * 480u, 1u << 20u);
  static_assert(full_capacity &&
                full_capacity->effective_capacity == (1u << 20u));

  require(backend_watchdog_max_pixel_samples(true) == watchdog_max_pixel_samples_per_dispatch,
          "a GPU dispatch lost its megakernel watchdog bound");
  require(backend_watchdog_max_pixel_samples(false) == std::numeric_limits<std::uint32_t>::max(),
          "a CPU dispatch was unexpectedly bounded");

  require(SchedulerTilePlan::make_megakernel(0u, 1u, 0u, 1u, 1u).empty(),
          "zero-width tile plan was accepted");
  require(SchedulerTilePlan::make_megakernel(1u, 1u, 0u, 0u, 1u).empty(),
          "zero-sample tile plan was accepted");

  // Contiguous row bands when 1 row * samples <= watchdog bound.
  const auto row_tiled =
      SchedulerTilePlan::make_megakernel(1920u, 1080u, 0u, 16u, 131072u);
  require_exact_tile_cover(1920u, 1080u, 0u, 16u, 131072u, row_tiled);

  // Wide-row sample-splitting fallback when 1 row * samples > watchdog bound.
  const auto wide_tiled =
      SchedulerTilePlan::make_megakernel(8192u, 4u, 10u, 64u, 131072u);
  require_exact_tile_cover(8192u, 4u, 10u, 64u, 131072u, wide_tiled);

  // Wavefront performs zero watchdog slicing when work <= uint32_max.
  const auto wf_single =
      SchedulerTilePlan::make_wavefront(1920u, 1080u, 0u, 256u);
  require(wf_single.size() == 1u && wf_single.front().row_count == 1080u &&
              wf_single.front().sample_count == 256u,
          "wavefront unnecessarily split fits-in-uint32 dispatch");

  // Bijective pixel/sample mapping.
  for (auto pixels = 1u; pixels <= 13u; ++pixels) {
    for (auto samples = 1u; samples <= 13u; ++samples) {
      const auto plan = PixelSampleDispatchPlan::make(pixels, samples);
      require(plan.has_value(), "valid PixelSampleDispatchPlan rejected");
      for (auto work = 0u; work < plan->work_count; ++work) {
        const auto decoded = plan->decode(work);
        require(decoded && plan->encode(decoded->pixel, decoded->sample_offset) == work,
                "pixel/sample decode is not a left inverse");
      }
      require(!plan->decode(plan->work_count) && !plan->encode(pixels, 0u) &&
                  !plan->encode(0u, samples),
              "out-of-domain pixel/sample coordinates were accepted");
    }
  }

  constexpr auto max_sample = std::numeric_limits<std::uint32_t>::max();
  require(VspgSampleMilestonePlan::make(max_sample - 3u, 4u, 0u, 16u).empty(),
          "overflowing half-open interval was accepted");
  require(VspgSampleMilestonePlan::make(0u, 2u, 7u, 8u).empty(),
          "VSPG plan exceeded total samples");

  const auto guided = VspgSampleMilestonePlan::make(0u, 8u, 0u, 8u);
  require(guided.size() == 4u, "power-of-two VSPG schedule was not split");
  constexpr std::array expected_counts{1u, 1u, 2u, 4u};
  constexpr std::array expected_filter{true, true, true, false};
  std::uint32_t guided_first = 0u;
  for (std::size_t index = 0u; index < expected_counts.size(); ++index) {
    require(guided[index].first == guided_first &&
                guided[index].count == expected_counts[index] &&
                guided[index].filter_volume_guiding == expected_filter[index],
            "canonical VSPG update schedule changed");
    guided_first += expected_counts[index];
  }

  const auto resumed = VspgSampleMilestonePlan::make(17u, 5u, 3u, 8u);
  require(resumed.size() == 2u && resumed[0].first == 17u &&
              resumed[0].count == 1u && resumed[0].filter_volume_guiding &&
              resumed[1].first == 18u && resumed[1].count == 4u &&
              !resumed[1].filter_volume_guiding,
          "resumed VSPG schedule lost its cumulative boundary");

  std::cout << "All scheduler tiling and dispatch invariants passed.\n";
  return EXIT_SUCCESS;
}
