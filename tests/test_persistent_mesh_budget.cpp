// SPDX-License-Identifier: Apache-2.0
#include "../src/render/schedule/memory/persistent_mesh_budget.h"
#include <iostream>
#include <limits>

int main() {
    using psycles::luisa_backend::detail::PersistentMeshBudget;
    if (PersistentMeshBudget::parse(nullptr)) { return 1; }
    for (const char *bad : {"", "-1", "1MiB", "0x10", "18446744073709551615"}) {
        try { static_cast<void>(PersistentMeshBudget::parse(bad)); return 2; }
        catch (const std::invalid_argument &) {}
    }
    auto check = PersistentMeshBudget::parse("1024");
    if (!check || check->limit() != (1ull << 30u) || check->used() != 0u) { return 3; }
    check->charge(1u << 28u);
    check->charge(3u << 28u);
    if (check->used() != check->limit()) { return 4; }
    for (auto amount : {std::uint64_t{1}, std::numeric_limits<std::uint64_t>::max()}) {
        try { check->charge(amount); return 5; }
        catch (const std::runtime_error &) {}
        if (check->used() != check->limit()) { return 6; }
    }
    std::cout << "persistent mesh byte guard passed\n";
    return 0;
}
