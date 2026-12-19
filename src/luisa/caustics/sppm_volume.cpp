#include "sppm_internal.h"

#include "../path_kernel_direct_light_task.h"
#include "../path_kernel_volume_shadow.h"

#include <psycles/luisa/volume_phase_set.h>

namespace psycles::luisa_backend::detail {

using namespace luisa::compute;

Float CausticPhotonMap::volume_radius(UInt iteration) const noexcept {
    // The track-length estimate is a 3D density. R goes to zero while
    // iterations * R^3 grows. Use one bandwidth per iteration, independent
    // of the current photon set, pixel order and number of medium events.
    return _settings.volume_radius * pow(iteration.cast<float>() + 1.f, -1.f / 7.f);
}

Int3 CausticPhotonMap::volume_cell(Float3 p, Float radius) const noexcept {
    return floor(p * (0.5f / radius)).cast<luisa::int3>();
}

void CausticPhotonMap::gather_volume(PathSampleContext &sample, Float3 position,
                                     const VolumePhaseSet &phases) const noexcept {
    if (!_volume_records) { return; }
    const auto pixel = sample.invocation.pixel;
    const auto medium = photon_medium_key(*_scene, *sample.volume.stack);
    const auto radius = volume_radius(sample.sample_index);
    const auto r2 = radius * radius;
    const auto lo = volume_cell(position - make_float3(radius), radius);
    const auto hi = volume_cell(position + make_float3(radius), radius);
    const auto axis = sample.ray->direction();
    auto flux = sample.spectrum().zero();
    UInt m = 0u;
    count(volume_visible);
    $for(k, 8u) {
        const auto c = lo + make_uint3(k & 1u, (k >> 1u) & 1u, (k >> 2u) & 1u).cast<luisa::int3>();
        $if(any(c > hi)) { $continue; };
        UInt id = (*_volume_heads)->read(hash_cell(c));
        $while(id != ~0u) {
            const auto curr_id = id;
            const auto h = (*_volume_records)->read(curr_id);
            id = h->incoming_next.w.bitcast<unsigned>();
            const auto p = h->position_medium.xyz();
            const auto delta = p - position;
            $if(!within_depth(sample, h->path) | (h->position_medium.w.bitcast<unsigned>() != medium.x) |
                (h->path.w != medium.y) |
                (dot(delta, delta) > r2) | any(volume_cell(p, radius) != c)) { $continue; };
            const auto f = phases.evaluate(axis, h->incoming_next.xyz());
            $if(f.valid) {
                // The eye collision estimator already includes sigma_s and
                // its sampling PDF. No surface cosine or extra sigma_s.
                flux += sample.spectrum_canon_from_chunk0(h->flux) * f.value;
                if (_guiding[1]) {
                    const auto pb = _guiding[1]->photon_block->read(curr_id);
                    $if((pb & 0x80000000u) == 0u) {
                        const auto old_pb = _guiding[1]->photon_block->atomic(curr_id).fetch_or(0x80000000u);
                        $if((old_pb & 0x80000000u) == 0u) {
                            _guiding[1]->block_hits->atomic(old_pb & 0x7fffffffu).fetch_add(1u);
                            _guiding[1]->domain_counts->atomic(0u).fetch_add(1u);
                        };
                    };
                }
                m += 1u;
            };
        };
    };
    $if(m > 0u) {
        count(volume_gathers);
        count(volume_merged, m);
        const auto rgb = photon_radiance(sample, flux *
            (3.f / (4.f * 3.141592653589793f * r2 * radius * float(_photons))));
        if (_volume_radiance) {
            (*_volume_radiance)->write(pixel, (*_volume_radiance)->read(pixel) + make_float4(rgb, 0.f));
        }
        // The contribution has at least one preceding interface event.
        accumulate_volume_light_film(sample, rgb, false);
    };
}

} // namespace psycles::luisa_backend::detail
