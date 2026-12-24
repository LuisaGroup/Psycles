// SPDX-License-Identifier: Apache-2.0
#include "../src/luisa/passes/nrc/nrc_transport.h"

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
    test_training();
  } catch (const std::exception &error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
