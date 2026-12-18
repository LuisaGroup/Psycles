#pragma once

#include "../path_tracer_internal.h"
#include <array>

namespace psycles::luisa_backend::detail {

struct SceneUploadBuildState;

// A virtual primitive is an exact triangle of a finite quad, never a cage face.
// Reserve a positive signed range for the SVM (which also indexes with int).
struct IndexedQuads {
    static constexpr std::uint32_t tag = 1u << 30u;
    static constexpr std::uint32_t page_bits = 22u;
    static constexpr std::uint32_t page_size = 1u << page_bits;
    static constexpr std::uint32_t page_count = tag >> page_bits;
    static constexpr std::uint32_t block_bits = 6u;
    static constexpr std::uint32_t block_size = 1u << block_bits;
    static constexpr std::uint32_t leaf_bits = 3u;
    static constexpr std::uint32_t leaf_size = 1u << leaf_bits;

    enum Field : std::uint32_t { position_normal, indices, uv, tangent, leaf_bounds, leaf_order, fields };
    static constexpr std::uint32_t heap_slots = fields * page_count;
    // A packed page has one xyz record per tangent plus one owner record
    // per group. The owner selects the prototype's generated coordinates.
    static constexpr std::uint32_t frame_group_bits = 6u;
    static constexpr std::uint32_t frame_group = 1u << frame_group_bits;
    static constexpr std::uint32_t frame_page_words = (page_size + page_size / frame_group) / 4u * 3u;
    enum class LeafFormat { direct, xyz, delta, adaptive };
    LeafFormat leaf_format{};
    bool use_leaf_mask{};
    // The address space holds at most tag / 2 quads. A raw leaf occupies
    // two words, so the page decisions fit in one kernel constant.
    static constexpr auto leaf_page_count = tag / (leaf_size * page_size);
    static_assert(leaf_page_count <= 32u);
    std::uint32_t xyz_pages{};
    [[nodiscard]] bool has_delta_pages() const noexcept {
        return leaf_format == LeafFormat::delta || leaf_format == LeafFormat::adaptive;
    }
    [[nodiscard]] bool packed_bounds() const noexcept {
        return leaf_format != LeafFormat::direct;
    }
    bool packed_frames{};
    bool split_frames{};
    // One bit per logical page, embedded only in mixed-format kernels.
    std::array<std::uint32_t, (page_count + 31u) / 32u> xyz_frame_pages{};
    bool split_uv{};
    bool packed_positions{};
    bool packed_uv{};
    std::uint32_t first_slot{};
    std::vector<Buffer<luisa::uint4>> pages;
    // Indexed by the virtual triangle number divided by block_size * 2.
    // x is the original shader record. y holds the count in the direct
    // layout, or a packed count and leaf remap link with compact bounds.
    Buffer<luisa::uint2> blocks;
    // Optional directory keyed by source blocks, before spatial reordering.
    // The physical index offset and center vertex are independent of the
    // logical triangle range, which remains identical with either layout.
    Buffer<luisa::uint2> packed_indices;
    std::vector<Buffer<luisa::compute::AABB>> retained_bounds;
    std::vector<ProceduralPrimitive> primitives;

    [[nodiscard]] std::uint32_t slot(Field field) const noexcept {
        return first_slot + page_count * field;
    }
};

void upload_indexed_quads(SceneUploadBuildState &state, const contract::SceneSnapshot &snapshot);

} // namespace psycles::luisa_backend::detail
