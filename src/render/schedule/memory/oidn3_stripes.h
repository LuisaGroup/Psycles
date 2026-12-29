// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <algorithm>
#include <stdexcept>

namespace psycles::render::detail::scheduler {

// Half-open intervals in absolute rows of a feature map. For a frontier E
// aligned to 32 input rows, the embedding has E/2 rows. A 3x3 convolution
// needs one future row, then pooling halves the available row count.
// This leaves E/32 - 1 after four pools, E/32 - 3 after both bottleneck
// convolutions. Each decoder doubles that count and consumes one more row.
struct OidnStripe {
    struct Rows {
        unsigned first, end;
        [[nodiscard]] unsigned count() const { return end - first; }
        [[nodiscard]] Rows doubled() const { return {2 * first, 2 * end}; }
    };

    static constexpr unsigned history = 128;
    unsigned begin, end, height;

    [[nodiscard]] Rows feature(unsigned level, unsigned delay) const {
        const auto ready = [&](unsigned frontier) {
            const auto rows = frontier >> (level + 1);
            return std::clamp(rows, delay, delay + (height >> (level + 1))) - delay;
        };
        return {ready(begin), ready(end)};
    }
    [[nodiscard]] Rows encoder(unsigned level) const {
        return feature(level, level ? 1 : 0);
    }
    [[nodiscard]] Rows decoder(unsigned level) const {
        return feature(level, (history >> (level + 1)) - 1);
    }

    // All five reconstruction stages use the same aligned color pyramid.
    // Each 5x5 kernel needs two rows on either side. The coarsest level
    // determines the furthest required color row, E - 128 + 4 * 16.
    [[nodiscard]] Rows colors() const {
        return {std::max(begin, history) - history,
                std::min(height, std::max(end, history - 64) - (history - 64))};
    }
};

struct OidnStripes {
    unsigned height{}, rows{};

    OidnStripes() = default;
    OidnStripes(unsigned padded_height, unsigned requested)
        : height{padded_height}, rows{std::min(padded_height, requested)} {
        if (!requested || requested % 32)
            throw std::invalid_argument{"OIDN 3 stripe height must be a positive multiple of 32"};
    }

    [[nodiscard]] unsigned feature_rows(unsigned level) const {
        // The oldest row still needed by a decoder is one row before
        // decoder.first. Keep it until all reads in this step finish.
        return std::min(height, rows + OidnStripe::history) >> (level + 1);
    }
    [[nodiscard]] unsigned color_rows() const { return std::min(height, rows + 64); }
    [[nodiscard]] unsigned filtered_rows(unsigned level) const {
        // The first fine pixel may need either of the last two coarse rows.
        return std::min(height >> level, (rows >> level) + 2);
    }
    template<typename F>
    void visit(F &&fn) const {
        const auto stop = height + OidnStripe::history;
        const auto step = rows == height ? stop : rows;
        for (unsigned i = 0; i < stop; i += step)
            fn(OidnStripe{i, std::min(i + step, stop), height});
    }
};
} // namespace psycles::render::detail::scheduler
