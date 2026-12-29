// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <luisa/core/basic_types.h>

#include <array>
#include <cstdint>
#include <filesystem>
#include <vector>

namespace psycles::render::detail::oidn3 {

// Channels before pixel shuffle. The coarsest head has only 25 filter
// taps. The other heads also predict four upsampling logits and a gate.
struct Block {
    unsigned input, spatial, output, head;
    bool expand;
};

inline constexpr Block blocks[] = {
    {128, 96, 96, 0, true}, {96, 96, 96, 0, true},
    {96, 128, 128, 0, true}, {128, 128, 128, 0, true},
    {128, 192, 192, 0, false}, {192, 128, 128, 100, false},
    {128, 96, 96, 120, true}, {96, 96, 96, 120, true},
    {96, 128, 128, 120, true}, {128, 128, 256, 120, true}};

struct Layer {
    unsigned input{}, output{}, weights{}, params{};
    float residual{};
};

struct PackedBlock {
    Layer spatial, expansion, projection, head;
};

struct Model {
    // K-major, with four signed lanes of four output channels per uint4.
    std::vector<luisa::uint4> weights;
    std::vector<luisa::float4> params;
    std::array<PackedBlock, 10> layers{};
};

struct ModelSize {
    unsigned weights{};
    unsigned params{64u * 3u + 65u * 8u}; // embedding incl. bias
    constexpr void add(unsigned in, unsigned out, unsigned k) {
        weights += in * out * k * k / 16u;
        params += 3u * out / 4u; // scale, bias, signed dot correction
    }
    constexpr ModelSize() {
        for (auto b : blocks) {
            add(b.input, b.spatial, 3);
            if (b.expand) {
                add(b.spatial, 2u * b.spatial, 1);
                if (b.output != 2u * b.spatial) add(2u * b.spatial, b.output, 1);
            }
            if (b.head) add(b.output, b.head, 1);
        }
    }
};
inline constexpr ModelSize model_size{};

[[nodiscard]] Model load_model(const std::filesystem::path &path);

} // namespace psycles::render::detail::oidn3
