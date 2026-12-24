#include "../src/render/world/geometry/attribute_packing.h"
#include "../src/render/world/geometry/indexed_vertex_packing.h"
#include "../src/render/world/geometry/triangle_packing.h"

#include <cstring>
#include <iostream>
#include <stdexcept>

namespace {
using namespace psycles::luisa_backend::detail::triangle_packing;

void check(bool ok, const char *what) {
    if (!ok) { throw std::runtime_error{what}; }
}

template<typename T>
void verify_attributes(const std::vector<T> &raw, bool expected) {
    namespace attr = psycles::luisa_backend::detail::attribute_packing;
    auto packed = raw;
    check(attr::encode(packed) == expected, "unexpected attribute layout");
    if (!expected) {
        check(raw.size() == packed.size() &&
              std::memcmp(raw.data(), packed.data(), raw.size()*sizeof(T)) == 0, "raw table changed");
        return;
    }
    check(4*packed.size() <= 3*raw.size(), "table failed savings threshold");
    for (U i = 0; i < raw.size(); ++i) {
        T value;
        if constexpr (sizeof(T) == sizeof(U)) {
            const auto word = std::bit_cast<U>(packed.at(i >> attr::sign_bits));
            const auto lane = i & (attr::sign_count - 1u);
            value = (word & attr::sign_tag) ? (word & (1u << lane) ? -1.f : 1.f)
                                            : packed.at(word + lane);
        } else {
            constexpr U lanes = sizeof(T)-sizeof(U);
            const auto header = std::bit_cast<std::array<U, sizeof(T)/sizeof(U)>>(packed.at(i/lanes));
            const auto index = header[0] + ((header[1 + (i%lanes)/4] >> (8*(i%4))) & 255u);
            value = packed.at(index);
        }
        check(std::memcmp(&value, &raw[i], sizeof(T)) == 0, "attribute lost precision");
    }
}

namespace vp = psycles::luisa_backend::detail::vertex_packing;

// Independent scalar reference for the shader address calculations, including
// unpadded final inputs, 32-bit middle deltas, and the per-block raw escape.
template<bool UV>
void verify_vertices(const std::vector<vp::Word> &input,
                     const std::vector<vp::Word> &packed) {
    for (U i = 0; i < input.size() * (UV ? 2u : 1u); ++i) {
        const U k = (i >> vp::group_bits) * (UV ? vp::uv_words : vp::position_words);
        const U j = i & (vp::group_size - 1u);
        const auto &h = packed.at(k);
        const bool wide = h[3] & vp::wide;
        const U sx = h[3] & vp::shift_mask;
        const U sz = (h[3] >> vp::z_shift_bits) & vp::shift_mask;
        check(wide || (sx && (UV || sz)), "invalid compact shift");
        const auto last = [&] { return packed.at((h[3] ^ vp::wide) + j / 4u)[j % 4u]; };
        if constexpr (UV) {
            const auto bits = packed.at(k + 1u + j / 4u)[j % 4u];
            const auto x = wide ? bits : h[0] + (bits >> sx);
            const auto y = wide ? last() : h[1] + (bits & ((1u << sx) - 1u));
            const auto &st = input.at(i / 2u);
            check(x == st[(i % 2u) * 2u] && y == st[(i % 2u) * 2u + 1u], "UV bits changed");
        } else {
            const auto &bits = packed.at(k + 1u + j / 2u);
            const auto lo = bits[2u * (j % 2u)], hi = bits[2u * (j % 2u) + 1u];
            const auto x = wide ? lo : h[0] + (lo >> sx);
            const auto y = wide ? hi : h[1] + ((lo & ((1u << sx) - 1u)) |
                                               ((hi & ((1u << sz) - 1u)) << sx));
            const auto z = wide ? last() : h[2] + (hi >> sz);
            const auto n = packed.at(k + vp::normal_offset + j / 4u)[j % 4u];
            check(input.at(i) == vp::Word{x, y, z, n}, "position or normal bits changed");
        }
    }
}

void test_vertices() {
    for (U count : {0u, 1u, 31u, 32u, 63u, 64u, 65u, 128u, 257u, 513u}) {
        std::vector<vp::Word> data(count);
        for (U i = 0; i < count; ++i) {
            const auto alternate = (i & 1u) ? UINT32_MAX : 0u;
            switch (i / 64u) {
                case 0u: data[i] = {i, 0x7fc00005u + i, 64u - i, 0x7fc00004u + i}; break;
                case 1u: data[i] = {alternate >> 1u, alternate, 0u, 0x80000000u}; break;
                case 2u: data[i] = {alternate, alternate, alternate, i}; break;
                default: data[i] = {i << 12u, i << 13u, i << 7u, 0x80000000u + i}; break;
            }
        }
        vp::Stats pos, uv;
        verify_vertices<false>(data, vp::encode<false, vp::Word>(data, pos));
        verify_vertices<true>(data, vp::encode<true, vp::Word>(data, uv));
        if (count > 192u) {
            check(pos.spills && pos.spills < pos.blocks && uv.spills && uv.spills < uv.blocks,
                  "missing narrow/wide coverage");
        }
    }
}

void test_attributes() {
    using psycles::compiler::cycles_svm::packed_float2;
    using psycles::compiler::cycles_svm::packed_float3;
    // Exercise all byte indices, the 256-value boundary, partial groups,
    // mixed scalar escapes, two distinct NaN payloads, and both zero signs.
    std::vector<float> signs;
    std::vector<packed_float2> uv;
    std::vector<packed_float3> tangents;
    for (U i = 0; i < 1027u; ++i) {
        const auto f = static_cast<float>(i < 256 ? i : i % 43);
        signs.push_back((i % 3) ? 1.f : -1.f);
        uv.push_back({f, -f});
        tangents.push_back({-f, f, f * .125f});
    }
    signs[13] = 0.f;
    signs[16] = -0.f;
    signs.back() = .125f;
    uv[256] = {0.f, -0.f};
    uv[257] = {-0.f, 0.f};
    tangents[259] = {1.f, 2.f, std::bit_cast<float>(0x7fc00001u)};
    tangents[260] = {1.f, 2.f, std::bit_cast<float>(0x7fc00002u)};
    verify_attributes(signs, true);
    verify_attributes(uv, true);
    verify_attributes(tangents, true);
    std::fill(signs.begin(), signs.end(), .25f);
    uv.resize(256);
    tangents.resize(255);
    verify_attributes(signs, false);
    verify_attributes(uv, false);
    verify_attributes(tangents, false);
}

void run() {
    constexpr auto smooth = psycles::contract::cycles_abi::shader_smooth_normal;
    for (const auto n : {64u, 65u, 511u, 1023u, 1024u, 1025u}) {
        std::vector<Triple> indices(n);
        std::vector<U> materials(n, inline_shader | smooth | 11u);
        for (U i = 0; i < n; ++i) {
            const auto base = i / block_size * 105931u;
            indices[i] = {base, base + 65535u, base + i};
        }
        if (n > 256u) {
            indices[65] = {0u, 65536u, UINT32_MAX};
            indices[190] = {0x80000005u, 0x80000006u, 0x80000007u};
            materials[85] ^= smooth;
            materials[92] = 0u; // an unoccupied primitive slot
            std::fill_n(materials.data() + 192, 64, 0u);
            materials.back() = 0x81234567u;
        }
        auto pairs = indices;
        auto directory = materials;
        Stats stats;
        check(encode(pairs, directory, stats), "expected compact representation");
        if (n > 256u) {
            check(stats.extended_blocks == 2u && stats.mixed_shaders >= 2u && stats.relative_blocks,
                  "missing escape or relative block");
        }
        for (U i = 0; i < n; ++i) {
            const auto h = (i / block_size) * 2u;
            const auto base = directory.at(h);
            const auto slot = directory.at(h + 1u);
            const auto shader = (slot & inline_shader) ? slot : directory.at(slot + i % block_size);
            check(shader == materials[i], "incorrect shader or decoration");
            const auto selected = [&](U v) { return i % 2u == 0u ? v & 65535u : v >> 16u; };
            const auto low = pairs.at(i / 2u);
            const bool extra = (base & extended) != 0u;
            const auto high = extra ? pairs.at((base ^ extended) + i % block_size / 2u) : Triple{};
            const auto get = [&](U lo, U hi) {
                return selected(lo) + (extra ? selected(hi) << 16u : base);
            };
            check(get(low.x, high.x) == indices[i].x && get(low.y, high.y) == indices[i].y &&
                  get(low.z, high.z) == indices[i].z, "incorrect triangle or corner order");
        }
    }

    Stats stats;
    std::vector<Triple> random(129, Triple{17u, UINT32_MAX, 0u});
    std::vector<U> mixed(129, 0u);
    check(!encode(random, mixed, stats) && random.size() == 129 && mixed.size() == 129 &&
          random.back().y == UINT32_MAX, "unprofitable packing changed the input");
    mixed.clear();
    check(!encode(random, mixed, stats), "inconsistent ranges accepted");
    random.resize(3);
    mixed.resize(3);
    check(!encode(random, mixed, stats), "small input should keep its layout");
}
} // namespace

int main() try {
    run();
    test_attributes();
    test_vertices();
    std::cout << "Triangle and attribute packing passed\n";
    return 0;
} catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
}
