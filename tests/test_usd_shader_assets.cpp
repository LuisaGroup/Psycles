#include "../src/bridge/usd/import/shader_assets.h"

#include <array>
#include <atomic>
#include <cstdlib>
#include <iostream>
#include <thread>

namespace {
using psycles::adapter::usd::stage_detail::ShaderFiles;
using Files = ShaderFiles<std::string>;
} // namespace

int main(int argc, char **argv) {
    if (argc != 2) return EXIT_FAILURE;
    const std::filesystem::path path{argv[1]};
    std::atomic<unsigned> calls{};
    std::atomic<bool> correct{true};
    const auto read = [&](Files &files, const Files *previous, unsigned id) {
        const auto name = std::to_string(id % 3u);
        const auto *result = files.get(previous, path, 1024u * 1024u, name,
            [&](const std::string &source) {
                ++calls;
                if (!source.starts_with("#pragma once")) correct = false;
                return name;
            });
        if (!result || *result != name) correct = false;
    };
    const auto batch = [&](Files &files, const Files *previous) {
        std::array<std::jthread, 12> workers;
        for (unsigned i = 0u; i < workers.size(); ++i) {
            workers[i] = std::jthread{[&, i] { read(files, previous, i); }};
        }
    };
    Files cold, warm, subset, expanded;
    batch(cold, nullptr);
    batch(warm, &cold);
    if (!correct || calls != 3u || cold.stats().files_read != 1u ||
        cold.stats().documents_parsed != 3u || warm.stats().files_read != 1u ||
        warm.stats().documents_reused != 3u || warm.stats().documents_parsed != 0u) {
        std::cerr << "Concurrent shader reads failed to share parsing or reuse results\n";
        return EXIT_FAILURE;
    }
    read(subset, &warm, 1u);
    batch(expanded, &subset);
    if (!correct || calls != 5u || subset.stats().documents_reused != 1u ||
        expanded.stats().documents_reused != 1u || expanded.stats().documents_parsed != 2u) {
        std::cerr << "A document absent from the previous import was retained\n";
        return EXIT_FAILURE;
    }
    std::cout << "12 workers, 1 source, 3 presets. Warm parses 0, reused 3. "
                 "After dropping two presets, parsed 2 and reused 1.\n";
    return EXIT_SUCCESS;
}
