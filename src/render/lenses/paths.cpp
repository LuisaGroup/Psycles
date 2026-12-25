#include <psycles/render/lenses/paths.h>
#include <psycles/render/lenses/transfer.h>
#include <psycles/render/lenses/prescription.h>

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace psycles::render::lenses::optics {
namespace {
// Build a strictly positive discrete mixture. Sampling uses the exact number
// of assigned integer tickets, including the final rounding correction.
void assign(std::vector<Path> &paths, const std::vector<double> &score, size_t first, size_t last,
            uint32_t tickets) {
    const auto count = last - first;
    if (!count || tickets < count) {
        throw std::invalid_argument("insufficient discrete samples for lens paths");
    }
    double sum = 0;
    for (size_t i = first; i < last; ++i) {
        sum += score[i];
    }
    double accum = 0;
    auto used = uint32_t{};
    for (size_t i = first; i < last; ++i) {
        const double uniform = 1. / static_cast<double>(count);
        const double guided = sum > 0. ? score[i] / sum : uniform;
        accum += .125 * uniform + .875 * guided;
        const uint32_t end =
            i + 1 == last ? tickets
                          : uint32_t(std::round(accum * (tickets - count))) + uint32_t(i - first + 1);
        if (end <= used || end > tickets) {
            throw std::runtime_error("non-monotone lens path distribution");
        }
        paths[i].tickets = end - used;
        used = end;
    }
}
} // namespace

std::vector<Path> distribute(const Prescription &lens) {
    const bool combined = lens.transport == Transport::combined;
    if (!combined && lens.transport != Transport::ghosts) {
        return {};
    }
    std::vector<Path> paths;
    std::vector<double> score;
    if (combined) {
        paths.push_back({});
        score.push_back(1.);
    }
    const auto start = paths.size();
    const auto count = int(lens.surfaces.size());
    std::vector<double> forward(count), back(count);
    std::vector<int> faces;
    for (int i = 0; i < count; ++i) {
        const auto &s = lens.surfaces[i];
        if (s.shape == Shape::stop) {
            continue;
        }
        faces.push_back(i);
        // A proposal only. Neither low Fresnel nor blockage may delete an
        // index sequence at another angle, position or wavelength.
        for (double nm : {line_F, line_d, line_C}) {
            const double n0 = lens.media[s.from].index(nm);
            const double n1 = lens.media[s.to].index(nm);
            forward[i] += transfer(n0, n1, 1, nm, lens.coatings[s.film]).R() / 3;
            back[i] += transfer(n1, n0, 1, nm, lens.coatings[s.film], true).R() / 3;
        }
    }
    for (int a : faces)
        for (int b : faces)
            if (a > b) {
                paths.push_back({a, b});
                score.push_back(forward[a] * back[b]);
            }
    if (paths.size() == start) {
        throw std::invalid_argument("ghosts need at least two interfaces");
    }
    const auto pairs_end = paths.size();
    if (lens.turns == 4) {
        for (size_t j = start; j < pairs_end; ++j)
            for (size_t k = start; k < pairs_end; ++k) {
                if (paths[j].b >= paths[k].a) {
                    continue;
                }
                if (paths.size() >= (1u << 20u)) {
                    throw std::invalid_argument("over a million lens paths, use two reflections");
                }
                paths.push_back({paths[j].a, paths[j].b, paths[k].a, paths[k].b});
                score.push_back(score[j] * score[k]);
            }
    }
    const auto total = abi::ticket_count;
    auto ghost_count = total;
    if (combined) {
        ghost_count = std::clamp(uint32_t(std::round(total * lens.ghost_fraction)), 1u, total - 1);
        paths.front().tickets = total - ghost_count;
    }
    const auto four_count = lens.turns == 4 ? ghost_count / 8u : 0u;
    assign(paths, score, start, pairs_end, ghost_count - four_count);
    if (lens.turns == 4) {
        assign(paths, score, pairs_end, paths.size(), four_count);
    }
    return paths;
}
} // namespace psycles::render::lenses::optics
