#pragma once

#include <psycles/compiler/cycles_svm_object_scene.h>
#include <psycles/contract/scene.h>
#include <luisa/core/basic_types.h>

#include <algorithm>
#include <cstdint>
#include <limits>
#include <map>
#include <vector>

namespace psycles::luisa_backend::detail {

// One row offset per object, one column per linked emitter, two exclusion
// bits per pair. The extra object entry handles invalid identities. Column
// zero is empty. The default row includes only unconditional exclusions.
struct LightLinkUpload {
    std::vector<std::uint32_t> words;
    std::vector<luisa::float2> contributions;
    bool receivers{};
    bool shadows{};

    [[nodiscard]] static bool needs_contributions(
        const contract::SceneSnapshot &scene,
        const compiler::cycles_svm::ObjectIdentityPlan &ids) {
        return (ids.background_index &&
                (scene.world_diffuse != 1.f || scene.world_specular != 1.f)) ||
               std::any_of(scene.lights.begin(), scene.lights.end(), [](const auto &entry) {
                   return entry.second.diffuse != 1.f || entry.second.specular != 1.f;
               });
    }

    [[nodiscard]] bool build(
        const contract::SceneSnapshot &scene,
        const compiler::cycles_svm::ObjectIdentityPlan &ids) {
        using U = std::uint32_t;
        constexpr U limit = std::numeric_limits<U>::max();
        const auto n = static_cast<std::size_t>(ids.object_count) + 1u;
        words.clear();
        contributions.clear();
        receivers = shadows = false;
        if (needs_contributions(scene, ids)) {
            contributions.resize(n, luisa::make_float2(1.f));
            if (ids.background_index) {
                contributions[*ids.background_index] =
                    luisa::make_float2(scene.world_diffuse, scene.world_specular);
            }
            for (const auto &[id, lamp] : scene.lights) {
                contributions[ids.light_indices.at(id)] =
                    luisa::make_float2(lamp.diffuse, lamp.specular);
            }
        }
        std::map<const contract::InstanceLightLinks *, U> rows;
        std::map<U, U> columns;
        for (const auto &[id, instance] : scene.instances) {
            const auto *links = instance.light_links.get();
            if (!links || !rows.try_emplace(links, 0u).second) { continue; }
            const auto include = [&](U index, bool shadow) {
                auto [it, inserted] = columns.try_emplace(index, static_cast<U>(columns.size() + 1u));
                if (shadow) { it->second |= 0x80000000u; }
                shadows |= shadow;
                receivers |= !shadow;
            };
            for (auto k : links->excluded_lights) {
                if (auto p = ids.light_indices.find(k); p != ids.light_indices.end()) {
                    include(p->second, false);
                }
            }
            for (auto k : links->excluded_shadow_lights) {
                if (auto p = ids.light_indices.find(k); p != ids.light_indices.end()) {
                    include(p->second, true);
                }
            }
            if (ids.background_index) {
                if (links->exclude_world) { include(*ids.background_index, false); }
                if (links->exclude_world_shadow) { include(*ids.background_index, true); }
            }
        }
        // Disabling shadow casting is equivalent to excluding every blocker
        // from this light. Keep its receiver links and the linked-light MIS
        // policy, including for sharp specular and background connections.
        // Lamps without individual links can share one extra column.
        std::vector<U> shadowless;
        if (ids.background_index && !scene.world_cast_shadow) {
            shadowless.push_back(*ids.background_index);
        }
        for (const auto &[id, light] : scene.lights) {
            if (!light.cast_shadow) { shadowless.push_back(ids.light_indices.at(id)); }
        }
        if (columns.empty() && shadowless.empty()) { return true; }
        shadows |= !shadowless.empty();
        const bool shared = std::any_of(shadowless.begin(), shadowless.end(),
            [&](U i) { return !columns.contains(i); });
        const std::size_t count = columns.size() + static_cast<std::size_t>(shared);
        const std::size_t stride = (count + 16u) / 16u;
        if (count >= 0x80000000ull || n > limit / 2u ||
            rows.size() + 1u > (limit - 2u * n) / stride) { return false; }
        words.resize(2u * n + (rows.size() + 1u) * stride, 0u);
        std::fill_n(words.begin(), n, static_cast<U>(2u * n));
        for (const auto &[index, col] : columns) { words[n + index] = col; }
        const auto defaults = 2u * n;
        for (const U index : shadowless) {
            U &entry = words[n + index];
            const U col = entry == 0u ? static_cast<U>(count) : entry & 0x7fffffffu;
            entry = col | 0x80000000u;
            words[defaults + col / 16u] |= 2u << (2u * (col % 16u));
        }
        auto offset = defaults + stride;
        for (auto &[links, row] : rows) {
            row = static_cast<U>(offset);
            if (!shadowless.empty()) {
                std::copy_n(words.data() + defaults, stride, words.data() + offset);
            }
            const auto set = [&](U index, U flag) {
                const auto col = words[n + index] & 0x7fffffffu;
                words[offset + col / 16u] |= flag << (2u * (col % 16u));
            };
            for (auto k : links->excluded_lights) {
                if (auto p = ids.light_indices.find(k); p != ids.light_indices.end()) {
                    set(p->second, 1u);
                }
            }
            for (auto k : links->excluded_shadow_lights) {
                if (auto p = ids.light_indices.find(k); p != ids.light_indices.end()) {
                    set(p->second, 2u);
                }
            }
            if (ids.background_index) {
                if (links->exclude_world) { set(*ids.background_index, 1u); }
                if (links->exclude_world_shadow) { set(*ids.background_index, 2u); }
            }
            offset += stride;
        }
        for (const auto &[id, instance] : scene.instances) {
            if (instance.light_links) {
                words[ids.instance_indices.at(id)] = rows.at(instance.light_links.get());
            }
        }
        return true;
    }
};

} // namespace psycles::luisa_backend::detail
