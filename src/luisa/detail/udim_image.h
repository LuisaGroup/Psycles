#pragma once

#include <psycles/compiler/cycles_svm_compiler.h>
#include <psycles/contract/scene.h>
#include <luisa/core/basic_types.h>

#include <algorithm>
#include <bit>
#include <cstdint>
#include <limits>
#include <map>
#include <string>
#include <utility>
#include <vector>

namespace psycles::luisa_backend::detail {

// The shader table addresses logical images. Preserve those indices, then
// append one ordinary sampler binding for each additional physical tile. The
// first tile keeps the authored image ID and the authored binding index.
struct UdimImageLayout {
    struct Tile {
        contract::ImageId parent;
        contract::ImageDesc image;
    };
    std::map<contract::ImageId, Tile> physical;
    // First logical_count pairs are (offset,count). Sampler counts are
    // bounded by INT32_MAX. If the high count bit is set, the two pairs
    // immediately before the span encode a float4 for missing tiles.
    // Each sorted span holds
    // (UDIM number,physical binding). Sparse tile IDs cost no empty slots.
    std::vector<luisa::uint2> lookup;
    std::uint32_t logical_count{};

    [[nodiscard]] bool needs_lookup(std::int32_t id) const noexcept {
        return id >= 0 && static_cast<std::uint32_t>(id) < logical_count &&
               lookup[static_cast<std::size_t>(id)].y != 0u;
    }

    [[nodiscard]] bool expand(
        const std::map<contract::ImageId, contract::ImageDesc> &images,
        std::vector<compiler::cycles_svm::ImageBinding> &bindings,
        std::uint64_t &next_id, std::string &diagnostic) {
        if (std::none_of(images.begin(), images.end(),
                         [](const auto &p) {
                             return p.second.udim.has_value() || p.second.first_row_at_v_zero;
                         })) {
            return true;
        }
        using namespace contract;
        constexpr auto max_id = std::numeric_limits<std::uint32_t>::max();
        constexpr auto max_binding = std::numeric_limits<std::int32_t>::max();
        if (bindings.size() > static_cast<std::size_t>(max_binding)) {
            diagnostic = "UDIM logical image count exceeds SVM addressing";
            return false;
        }
        logical_count = static_cast<std::uint32_t>(bindings.size());
        lookup.assign(logical_count, luisa::make_uint2(0u));
        // Bit 30 of the count means the native first row corresponds to V=0.
        constexpr auto first_row_flag = 0x40000000u;
        bool custom_origin = false;
        for (std::uint32_t i = 0; i < logical_count; ++i) {
            const auto it = images.find(ImageId{bindings[i].resource_id});
            if (!bindings[i].nishita && it != images.end() && it->second.first_row_at_v_zero) {
                lookup[i].y = first_row_flag;
                custom_origin = true;
            }
        }
        for (const auto &[id, parent] : images) {
            if (!parent.udim) { continue; }
            std::map<std::uint32_t, const ImageUdimTileDesc *> tiles;
            for (const auto &tile : parent.udim->tiles) {
                if (tile.tile_id < 1001u || !tiles.emplace(tile.tile_id, &tile).second) {
                    diagnostic = "Invalid or repeated UDIM " + std::to_string(tile.tile_id) +
                                 " in image '" + parent.name + "'";
                    return false;
                }
            }
            std::vector<std::pair<std::uint32_t, ImageId>> ids;
            for (const auto &[number, src] : tiles) {
                if (parent.load_failed || src->load_failed ||
                    (src->source_path.empty() && src->encoded_data.empty())) {
                    continue;
                }
                if (!ids.empty() && next_id > max_id) {
                    diagnostic = "UDIM tiles exceed the Luisa bindless address space";
                    return false;
                }
                const auto physical_id = ids.empty() ? id : ImageId{next_id++};
                ids.emplace_back(number, physical_id);
                auto &dst = physical[physical_id];
                dst.parent = id;
                dst.image = ImageDesc{
                    .name = src->source_path.empty() ? parent.name : src->source_path,
                    .source_format = parent.source_format,
                    .color_space = parent.color_space,
                    .alpha_type = parent.alpha_type,
                    .width = src->width,
                    .height = src->height,
                    .source_path = src->source_path,
                    .encoded_data = src->encoded_data};
            }
            if (ids.empty()) {
                // Never try to open the template as an ordinary image.
                physical[id] = Tile{id, ImageDesc{.name = parent.name, .load_failed = true}};
                continue;
            }
            for (std::uint32_t i = 0; i < logical_count; ++i) {
                if (bindings[i].nishita || bindings[i].resource_id != id.value) {
                    continue;
                }
                const auto &udim = *parent.udim;
                const bool fallback = udim.missing_value.has_value();
                if (ids.size() >= first_row_flag ||
                    ids.size() + (fallback ? 2u : 0u) > max_id - lookup.size() ||
                    ids.size() - 1u > static_cast<std::size_t>(max_binding) - bindings.size()) {
                    diagnostic = "UDIM sampler table exceeds SVM addressing";
                    return false;
                }
                if (fallback) {
                    const auto v = udim.missing_value.value_or(Vec4f{0.f, 0.f, 0.f, 0.f});
                    const auto bits = [](float x) { return std::bit_cast<std::uint32_t>(x); };
                    lookup.emplace_back(luisa::make_uint2(bits(v.x), bits(v.y)));
                    lookup.emplace_back(luisa::make_uint2(bits(v.z), bits(v.w)));
                }
                const auto flags = lookup[i].y | (fallback ? 0x80000000u : 0u);
                lookup[i] = luisa::make_uint2(static_cast<std::uint32_t>(lookup.size()),
                                              static_cast<std::uint32_t>(ids.size()) | flags);
                // An integer seam belongs to the next tile. Within a tile the
                // filter footprint must not wrap around to its opposite edge.
                bindings[i].extension = compiler::cycles_svm::ImageExtension::extend;
                for (const auto &[number, physical_id] : ids) {
                    auto index = i;
                    if (physical_id != id) {
                        auto binding = bindings[i];
                        binding.resource_id = physical_id.value;
                        index = static_cast<std::uint32_t>(bindings.size());
                        bindings.push_back(binding);
                    }
                    lookup.emplace_back(luisa::make_uint2(number, index));
                }
            }
        }
        if (!custom_origin && lookup.size() == logical_count) {
            lookup.clear();
            logical_count = 0u;
        }
        return true;
    }
};

} // namespace psycles::luisa_backend::detail
