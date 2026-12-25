// SPDX-License-Identifier: Apache-2.0
#include "../src/render/integrators/transport/ris/reservoir.h"

#include <array>
#include <cmath>
#include <iostream>

namespace ris = psycles::render::detail::ris;

int main() {
  // One candidate has zero target. It contributes to M, cannot win and
  // receives no draw in this stream. The other two have weights 1 and 3.
  constexpr std::array weights{1.f, 0.f, 3.f};
  constexpr std::array values{2.f, 0.f, 12.f};
  constexpr unsigned trials = 256;
  std::array<unsigned, 3> counts{};
  double integral = 0.0;
  for (unsigned i = 0; i < trials; ++i) {
    unsigned winner = weights.size();
    unsigned draws = 0;
    float sum = 0.f;
    for (unsigned j = 0; j < weights.size(); ++j) {
      if (weights[j] <= 0.f) { continue; }
      if (ris::update(sum, weights[j], [&] {
            ++draws;
            return static_cast<float>(i) / trials;
          })) {
        winner = j;
      }
    }
    if (draws != 2 || winner >= weights.size() || sum != 4.f) { return 1; }
    ++counts[winner];
    integral += values[winner] * ris::normalization(sum, float(weights.size()), weights[winner]);
  }
  if (counts != std::array{64u, 0u, 192u}) { return 2; }
  if (std::abs(integral / trials - 14. / 3.) > 1.e-6) { return 3; }
  if (ris::replaces(0.f, 0.f, 0.f) || ris::replaces(4.f, 3.f, .75f) ||
      !ris::replaces(4.f, 3.f, std::nextafter(.75f, 0.f))) { return 4; }
  std::cout << "RIS selection, stream addresses, normalization and boundary passed\n";
}
