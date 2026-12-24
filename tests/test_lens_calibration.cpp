#include <psycles/io/lens_prescription.h>
#include <psycles/render/lenses/calibration.h>
#include <psycles/render/lenses/table.h>

#include <algorithm>
#include <cmath>
#include <vector>

int main(int argc, char **argv) {
    if (argc != 2) return 1;
    const auto lens = psycles::io::load_pbrt_lens(argv[1], 35.f, 40.f, 12.f);
    if (!lens.valid() || lens.surfaces.size() != 3u ||
        std::abs(lens.surfaces.front().opening - .006f) > 1.e-7f) return 2;
    using namespace psycles::render::lenses;
    std::vector<float> block;
    append_calibration(lens, block);
    if (block.size() != surface_base + 4u * lens.surfaces.size() ||
        block[lens_header] != 3.f || block[surface_base] != lens.surfaces.front().vertex_z) return 3;
    // Exercise both the shared sensor buffer and an unaligned independent prefix.
    for (auto prefix : {13u, 1024u}) {
        std::vector<float> packed(prefix, -1.f);
        append_calibration(lens, packed);
        if (!std::all_of(packed.begin(), packed.begin() + prefix, [](float v) { return v == -1.f; }) ||
            !std::equal(packed.begin() + prefix, packed.end(), block.begin(), block.end())) return 4;
    }
    using Ops = ScalarOps<float>;
    const auto axial = initial_ray<Ops>(0.f, 0.f, 0.f, 0.f, lens.surfaces.front().vertex_z);
    const auto ray = transmit<Ops>(lens, axial);
    return ray.valid && std::abs(ray.dz - 1.f) < 1.e-6f ? 0 : 5;
}
