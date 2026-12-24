#include "../src/render/world/geometry/indexed_quad_packing.h"
#include "../src/render/world/geometry/indexed_quad_batch.h"

#include <iostream>
#include <stdexcept>

namespace {
using namespace psycles::luisa_backend::detail::quad_packing;

void check(bool value, const char *what) {
    if (!value) { throw std::runtime_error{what}; }
}

constexpr bool check_quad_batches() {
    using psycles::luisa_backend::detail::quad_batch_size;
    const auto cost = [](std::size_t i) { return std::uint64_t{8u} >> i; };
    const auto none = [](std::size_t) { return std::uint64_t{0u}; };
    const auto mixed = [](std::size_t i) { return i == 1u ? 0u : 8u; };
    const auto huge = [](std::size_t) { return UINT64_MAX / 3u; };
    return quad_batch_size(0u, 4u, 30u, cost) == 0u &&
           quad_batch_size(4u, 4u, 30u, cost) == 4u &&
           quad_batch_size(4u, 4u, 29u, cost) == 3u &&
           quad_batch_size(4u, 2u, 30u, cost) == 2u &&
           quad_batch_size(4u, 1u, 30u, cost) == 1u &&
           quad_batch_size(4u, 4u, 0u, cost) == 1u &&
           quad_batch_size(4u, 4u, 14u, cost) == 1u &&
           quad_batch_size(4u, 4u, 30u, mixed) == 1u &&
           quad_batch_size(4u, 4u, 30u, none) == 1u &&
           quad_batch_size(4u, 4u, UINT64_MAX, huge) == 1u;
}
static_assert(check_quad_batches());

using Faces = std::array<Quad, block_size>;

Faces tiles(bool flip, std::uint32_t start = 0u) {
    Faces result{};
    for (std::uint32_t i = 0; i < block_size; i += 4u) {
        const auto first = start + (i / 4u) * 9u;
        result[i] = {0, 1, 4, 3};
        result[i + 1] = {1, 2, 5, 4};
        result[i + 2] = {4, 5, 8, 7};
        result[i + 3] = {3, 4, 7, 6};
        for (auto &q : std::span{result}.subspan(i, 4u)) {
            for (auto &v : q) { v += first; }
            if (flip) { std::swap(q[1], q[3]); }
        }
    }
    return result;
}

// Independently reconstruct the nine lattice values in row-major order.
Quad recover(const Block &block, std::uint32_t face) {
    if (!(block.flags & grid)) { return block.words[face]; }
    const auto tile = face / 4u;
    const auto base = block.first_center - history;
    const auto corner = [&](std::uint32_t i) {
        return (block.flags & wide) ? block.words[tile * 2u][i] : base + (block.words[tile][i] & 65535u);
    };
    const auto edge = [&](std::uint32_t i) {
        return (block.flags & wide) ? block.words[tile * 2u + 1u][i] : base + (block.words[tile][i] >> 16u);
    };
    const std::array p{corner(0), edge(0), corner(1), edge(3), block.first_center + tile,
                       edge(1), corner(3), edge(2), corner(2)};
    const auto child = face % 4u;
    const auto i = (block.flags & reverse) ? (4u - child) % 4u : child;
    const auto a = i == 0u ? 0u : i == 1u ? 1u : i == 2u ? 4u : 3u;
    return {p[a], p[a + 1u], p[a + 4u], p[a + 3u]};
}

void run() {
    constexpr auto half = default_base / triangles_per_block;
    static_assert(primitive_base(93u, half) == default_base);
    static_assert(primitive_base(93u, half + 1u) == default_base - triangles_per_block);
    static_assert(primitive_base(default_base + 1u, 1u) == default_base + 2u);
    constexpr auto last = primitive_base(128u, 2u * half - 1u);
    static_assert(last == 128u);
    static_assert(primitive_base(0u, 2u * half) == 0u);
    for (auto blocks : {0u, half * 2u - 1u, half * 2u, half * 2u + 1u}) {
        bool invalid = false;
        try { (void)primitive_base(129u, blocks); }
        catch (const std::overflow_error &) { invalid = true; }
        check(invalid, "overlapping primitive ranges were accepted");
    }
    for (auto offset : {0u, 16u, default_base / 2u, quad_limit - index_alignment}) {
        const auto entry = pack_address(offset) | grid | wide;
        check((entry & address_mask) * index_alignment == offset, "packed quad address");
        check((entry & ~address_mask) == (grid | wide), "quad flags changed");
    }
    for (auto offset : {1u, 15u, quad_limit, UINT32_MAX}) {
        bool invalid = false;
        try { (void)pack_address(offset); }
        catch (const std::overflow_error &) { invalid = true; }
        check(invalid, "invalid packed index address was accepted");
    }
    // Include the last possible full block and offsets above the old split.
    constexpr auto last_start = (quad_limit - block_size) / 4u;
    for (std::uint32_t count = 1u; count <= block_size; ++count) {
        check(pack_leaf_block(count, false, 429u) == count - 1u, "implicit leaf order");
        for (auto base : {0u, 16u, 1u << 27u, (1u << 22u) - map_alignment, last_start}) {
            const auto code = pack_leaf_block(count, true, base);
            check((code & 63u) + 1u == count && (code >> 6u), "leaf block length");
            for (std::uint32_t i = 0; i < count; ++i) {
                const auto link = ((code >> 6u) - 1u) * map_alignment + (i / 8u) * 2u + 1u;
                check(link - 1u + (i % 8u) / 4u == base + i / 4u, "leaf link");
            }
        }
    }
    for (const auto invalid_base : {1u, 2u, quad_limit / 4u, UINT32_MAX}) {
        bool bad = false;
        try { (void)pack_leaf_block(3u, true, invalid_base); }
        catch (const std::overflow_error &) { bad = true; }
        check(bad, "invalid leaf remap address was accepted");
    }
    constexpr std::uint32_t count = 68000u;
    for (const auto start : {0u, 69471u, (1u << 30u) - count}) {
        std::vector<std::uint32_t> src;
        Encoder encoder(count, start);
        const auto emit = [&](std::uint32_t id) { src.push_back(id); };
        const auto verify = [&](std::span<const Quad> q, std::uint32_t flags) {
            Block b;
            encoder.encode(q, b, emit);
            check(b.flags == flags, "unexpected representation");
            check(b.word_count() == (flags & wide ? 32u : flags & grid ? 16u : 64u), "incorrect stride");
            for (std::uint32_t i = 0; i < q.size(); ++i) {
                const auto v = recover(b, i);
                for (auto j = 0; j < 4; ++j) {
                    check(src.at(v[j] - start) == q[i][j], "source corner changed");
                }
            }
        };
        verify(tiles(false), grid);
        verify(tiles(true, 200), grid | reverse);
        auto seam = tiles(false, 400);
        seam.back()[1] = 600;
        verify(seam, 0u);
        verify(tiles(false), 0u); // a previously emitted center is not implicit
        verify(std::span{seam}.first(7), 0u);
        Faces soup{};
        for (auto v = 640u; v < 66200u;) {
            for (auto &q : soup) { for (auto &x : q) { x = v++; } }
            verify(soup, 0u);
        }
        auto far = tiles(true, 67100);
        far[0][0] = 0u;
        verify(far, grid | reverse | wide);
        encoder.finish(emit);
        std::sort(src.begin(), src.end());
        check(src.size() == count, "duplicated vertices");
        for (std::size_t i = 0; i < src.size(); ++i) { check(src[i] == i, "missing vertex"); }
    }
    Encoder invalid(5u, 0u);
    Block result;
    bool rejected = false;
    try { invalid.encode(tiles(false), result, [](auto) {}); }
    catch (const std::out_of_range &) { rejected = true; }
    check(rejected, "invalid vertex was accepted");
}
} // namespace

int main() try {
    run();
    std::cout << "Indexed quad packing passed\n";
    return 0;
} catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
}
