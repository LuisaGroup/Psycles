// SPDX-License-Identifier: Apache-2.0
#include "../src/render/integrators/transport/nrc/transport.h"
#include "../include/psycles/core/render_memory.h"

#include <array>
#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <vector>

namespace {
using namespace psycles::luisa_backend::detail::nrc;

void require(bool ok, const char *message) {
  if (!ok) { throw std::runtime_error(message); }
}

template<typename Value>
struct Buffer {
  std::vector<Value> data;
  explicit Buffer(unsigned size, Value init = {}) : data(size, init) {}
  Value read(unsigned i) const { return data.at(i); }
  void write(unsigned i, Value v) { data.at(i) = v; }
};

struct Record {
  float prefix{};
  float weight{};
  unsigned queries{};
  unsigned direct{};
  unsigned scatters{};
};

void shade(Record &r, unsigned mode, bool ready, bool delta, bool spread, float beta) {
  visit_nrc_surface(mode, ready, delta, spread,
      [](bool predicate, auto yes, auto no) { if (predicate) { yes(); } else { no(); } },
      [&] {
        ++r.queries;
        r.weight = nrc_suffix_weight(beta, 0.5f);
      },
      [&] {
        ++r.direct;
        r.prefix += beta * 17.0f;
      },
      [&] { ++r.scatters; });
}

void resolve(const Record &r, float frozen_response, Buffer<float> &film,
             Buffer<unsigned> &counts, unsigned id) {
  float radiance = r.prefix;
  if (r.queries) {
    radiance = nrc_add_suffix(radiance, r.weight, frozen_response, [](float c) { return c; });
  }
  nrc_commit_sample(film, counts, id, radiance);
}

void test_surface_routing() {
  for (unsigned mode : {0u, 1u, 2u}) {
    for (bool ready : {false, true}) {
      for (bool delta : {false, true}) {
        for (bool spread : {false, true}) {
          Record r;
          shade(r, mode, ready, delta, spread, 0.25f);
          const bool query = ready && !delta && (mode == 1u || (mode == 0u && spread));
          require(r.queries == unsigned(query), "unexpected cache selection");
          require(r.direct == unsigned(!query && !delta), "NEE duplicated or omitted");
          require(r.scatters == unsigned(!query), "wrong scatter count");
        }
      }
    }
  }
}

void test_delayed_suffix() {
  // Two fixed responses at the inference boundary. The second is the
  // binary16 rounding of the first (0x4400). No network or device required.
  for (float response : {4.0009765625f, 4.0f}) {
    Buffer<float> film(1u, 2.0f);
    Buffer<unsigned> counts(1u, 7u);
    Record r;
    shade(r, 1u, true, true, true, 1.0f);
    require(r.queries == 0u && r.scatters == 1u && r.direct == 0u,
            "delta chain must continue");
    // A quarter-throughput ray reaches an emissive rough surface.
    r.prefix = 0.25f * 3.0f;
    shade(r, 0u, true, false, true, 0.25f);
    require(r.queries == 1u && r.scatters == 1u && r.direct == 0u,
            "terminated suffix also scattered or evaluated direct light");
    require(film.read(0u) == 2.0f && counts.read(0u) == 7u, "trace wrote film early");
    resolve(r, response, film, counts, 0u);
    require(film.read(0u) == 2.75f + response / 8.0f, "wrong suffix or prefix weight");
    require(counts.read(0u) == 8u, "query must complete one sample");
    resolve(Record{0.5f}, response, film, counts, 0u);
    require(film.read(0u) == 3.25f + response / 8.0f && counts.read(0u) == 9u,
            "miss must complete exactly once without cache");
  }
}

struct Window {
  unsigned window_x, window_y, full_width, width, height;
};

struct Event {
  unsigned pixel, sample, path_input, filter_input;
  unsigned queries, direct, scatters;
  float radiance;
  bool operator==(const Event &) const = default;
};

// Compare the same frozen response with serial resolve and a separate
// reverse-order resolve stage. Film storage is deliberately local to each crop.
std::vector<Event> render_fixture(Window w, bool staged, float response, unsigned sample) {
  const unsigned n = w.width * w.height;
  const unsigned pass_seed = 0x14a21u + sample;
  constexpr unsigned seed = 31u;
  std::vector<Event> events(n);
  std::vector<Record> records(n);
  Buffer<float> film(n);
  Buffer<unsigned> counts(n);
  const auto finish = [&](unsigned i) {
    resolve(records[i], response, film, counts, i);
    require(counts.read(i) == 1u, "staged resolve count");
    events[i].radiance = film.read(i);
  };
  for (unsigned i = 0u; i < n; ++i) {
    const auto key = nrc_raster_key(w, i % w.width, i / w.width);
    auto &r = records[i];
    switch (key.pixel % 4u) {
      case 0u: r.prefix = 0.25f; break; // environment miss
      case 1u: r.prefix = 1.5f; break;  // light hit
      case 2u:
        r.prefix = 0.75f;              // analytic emission before cache
        shade(r, 0u, true, false, true, 0.25f);
        break;
      default:
        shade(r, 0u, true, true, true, 1.0f);
        shade(r, 0u, true, false, false, 0.125f);
        break;
    }
    events[i] = {key.pixel, sample, key.path_input(pass_seed), key.filter_input(seed),
                 r.queries, r.direct, r.scatters, 0.0f};
    if (!staged) { finish(i); }
  }
  if (staged) {
    for (unsigned i = n; i > 0u; --i) {
      require(counts.read(i - 1u) == 0u, "premature sample count");
      finish(i - 1u);
    }
  }
  return events;
}

void test_crop_keys() {
  for (float response : {4.0009765625f, 4.0f}) {
    for (unsigned sample : {0u, 19u}) {
      const auto full = render_fixture({0u, 0u, 11u, 11u, 7u}, false, response, sample);
      for (unsigned i = 0u; i < full.size(); ++i) {
        require(full[i].pixel == i &&
                    full[i].path_input == (i ^ (0x14a21u + sample) ^ 0xbb67ae85u) &&
                    full[i].filter_input == (i ^ (31u * 0x9e3779b9u) ^ 0x13579bdfu),
                "full-frame seed changed");
      }
      // Uneven tiles of a nonzero-origin crop, including a partial last row.
      for (const Window w : {Window{2u, 1u, 11u, 7u, 5u}, Window{2u, 1u, 11u, 3u, 4u},
                             Window{5u, 1u, 11u, 4u, 4u}, Window{2u, 5u, 11u, 7u, 1u}}) {
        const auto crop = render_fixture(w, true, response, sample);
        for (unsigned i = 0u; i < crop.size(); ++i) {
          const auto base = w.window_y * 11u + w.window_x;
          require(crop[i] == full.at(base + i / w.width * 11u + i % w.width),
                  "crop changed stream key, event routing or resolved sample");
        }
      }
    }
  }
}

using psycles::core::RenderMemoryPlan;

void test_storage() {
  RenderMemoryPlan plan{};
  plan.request(0u, 64u);       // cold
  plan.request(256u, 128u);    // smaller crop reuses high water
  plan.request(32u, 1024u);    // old buffer still in flight
  plan.request(16u, 16u);      // same shape
  require(plan.current == 304u && plan.additional == 1088u, "growth accounting");
  require(plan.retained == 1360u && plan.peak() == 1392u, "replacement peak");
  plan.request(0u, 1ull << 34u);
  require(plan.peak() == (1ull << 34u) + 1392u, "large image accounting");
}

void test_storage_merge() {
  constexpr auto combined = [] {
    RenderMemoryPlan pass{};
    pass.request(4u, 8u);
    RenderMemoryPlan scheduler{};
    scheduler.request(16u, 8u);
    scheduler.request(0u, 32u);
    pass.merge(scheduler);
    return pass;
  }();
  static_assert(combined.current == 20u && combined.additional == 40u);
  static_assert(combined.retained == 56u && combined.peak() == 60u);
}

void test_storage_saturation() {
  constexpr auto limit = UINT64_MAX;
  RenderMemoryPlan live{};
  live.request(limit - 2u, limit - 1u);
  require(live.peak() == limit && live.retained == limit - 1u,
          "replacement peak wrapped or changed retained bytes");
  auto grown = live;
  grown.request(3u, 4u);
  require(grown.current == limit && grown.additional == limit &&
              grown.retained == limit && grown.peak() == limit,
          "accumulated requests wrapped");

  RenderMemoryPlan reuse{};
  reuse.request(3u, 0u);
  live.merge(reuse);
  require(live.current == limit && live.additional == limit - 1u &&
              live.retained == limit && live.peak() == limit,
          "merged reuse distorted allocation bytes");
  RenderMemoryPlan cold{};
  cold.request(0u, 2u);
  live.merge(cold);
  require(live.additional == limit && live.peak() == limit,
          "merged allocations wrapped");
}

void test_training() {
  for (unsigned warmup = 0; warmup <= 20; ++warmup) {
    for (bool ready : {false, true}) {
      const auto schedule = nrc_training_schedule(ready, warmup, 2u);
      const auto expected = !ready && warmup > 2u ? warmup : 2u;
      const auto rounds = expected < 4u ? 1u : (expected < 8u ? expected / 2u : 4u);
      unsigned version = 0u;
      std::vector<unsigned> target_versions;
      schedule.record([&](unsigned round) {
        require(round == target_versions.size(), "round out of order");
        target_versions.push_back(version);
        return 31u + round;
      }, [&](unsigned seed) {
        require(seed == 30u + target_versions.size(), "training reused stale targets");
        ++version;
      });
      require(version == expected && target_versions.size() == rounds, "wrong update cadence");
      for (unsigned i = 0u; i < rounds; ++i) {
        require(target_versions[i] == i * (expected / rounds), "wrong target EMA version");
      }
    }
  }
  unsigned probes = 0u;
  const auto supported = [&] { ++probes; return true; };
  require(!nrc_use_cooperative(0x201u, supported) && probes == 0u, "force FP32 ignored");
  require(!nrc_use_cooperative(0u, [] { return false; }), "unsupported FP16 chosen");
  require(nrc_use_cooperative(0x100u, supported) && probes == 1u, "FP16 path disabled");
}
} // namespace

int main() {
  try {
    test_surface_routing();
    test_delayed_suffix();
    test_crop_keys();
    test_training();
    test_storage();
    test_storage_merge();
    test_storage_saturation();
  } catch (const std::exception &error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
