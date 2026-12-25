#include "caustic.h"

#include "../../../schedule/queues/warp_append_task_queue.h"

#include "../direct/task.h"
#include "../volume/shadow.h"

#include <psycles/render/integrators/transport/phase/mixture.h>

namespace psycles::render::detail {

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
    if (!_buffers.volume_records) { return; }
    const auto pixel = sample.invocation.pixel;
    const auto medium = photon_medium_key(*_scene, *sample.volume.stack);
    const auto radius = volume_radius(sample.sample_index);
    const auto r2 = radius * radius;
    const auto lo = volume_cell(position - make_float3(radius), radius);
    const auto hi = volume_cell(position + make_float3(radius), radius);
    const auto axis = sample.ray->direction();
    auto flux = sample.spectrum().zero();
    UInt m = 0u;
    count_active(volume_visible, def(true));
    $for(k, 8u) {
        const auto c = lo + make_uint3(k & 1u, (k >> 1u) & 1u, (k >> 2u) & 1u).cast<luisa::int3>();
        $if(any(c > hi)) { $continue; };
        const auto bucket = hash_cell(c);
        const auto begin = (*_buffers.volume_cell_offsets)->read(bucket);
        const auto end = (*_buffers.volume_cell_offsets)->read(bucket + 1u);
        $for(off, end - begin) {
            const auto idx = begin + off;
            const auto hot = (*_buffers.volume_sorted_hot)->read(idx);
            const auto p = hot.xyz();
            const auto delta = p - position;
            $if((hot.w.bitcast<unsigned>() != medium.x) |
                (dot(delta, delta) > r2) |
                any(volume_cell(p, radius) != c)) { $continue; };
            const auto curr_id = (*_buffers.volume_sorted_id)->read(idx);
            const auto h = (*_buffers.volume_records)->read(curr_id);
            $if(!within_depth(sample, h->path) | (h->path.w != medium.y)) { $continue; };
            const auto f = phases.evaluate(axis, h->incoming_pad.xyz());
            $if(f.valid) {
                // The eye collision estimator already includes sigma_s and
                // its sampling PDF. No surface cosine or extra sigma_s.
                flux += sample.spectrum_canon_from_chunk0(h->flux) * f.value;
                if (_buffers.guiding[1]) {
                    const auto pb = _buffers.guiding[1]->photon_block->read(curr_id);
                    Bool newly_marked = false;
                    $if((pb & 0x80000000u) == 0u) {
                        const auto old_pb = _buffers.guiding[1]->photon_block->atomic(curr_id).fetch_or(0x80000000u);
                        $if((old_pb & 0x80000000u) == 0u) {
                            warp_atomic_histogram_add(
                                luisa::compute::Expr<
                                    luisa::compute::Buffer<luisa::uint>>{
                                    _buffers.guiding[1]->block_hits},
                                old_pb & 0x7fffffffu,
                                _scene->device.compute_warp_size());
                            newly_marked = true;
                        };
                    };
                    if (_scene->device.compute_warp_size() > 1u) {
                        const auto hit_count = warp_active_count_bits(newly_marked);
                        $if((hit_count > 0u) & warp_is_first_active_lane()) {
                            _buffers.guiding[1]->domain_counts->atomic(0u).fetch_add(hit_count);
                        };
                    } else {
                        $if(newly_marked) {
                            _buffers.guiding[1]->domain_counts->atomic(0u).fetch_add(1u);
                        };
                    }
                }
                m += 1u;
            };
        };
    };
    if (_settings.statistics) {
        if (_scene->device.compute_warp_size() > 1u) {
            const auto nonempty = warp_active_count_bits(m != 0u);
            const auto hits = warp_active_sum(m);
            $if(warp_is_first_active_lane()) {
                $if(nonempty != 0u) { count(volume_gathers, nonempty); };
                $if(hits != 0u) { count(volume_merged, hits); };
            };
        } else {
            $if(m != 0u) {
                count(volume_gathers);
                count(volume_merged, m);
            };
        }
    }
    $if(m > 0u) {
        const auto rgb = photon_radiance(sample, flux *
            (3.f / (4.f * 3.141592653589793f * r2 * radius * float(_buffers.photons))));
        if (_buffers.volume_radiance) {
            (*_buffers.volume_radiance)->write(pixel, (*_buffers.volume_radiance)->read(pixel) + make_float4(rgb, 0.f));
        }
        // The contribution has at least one preceding interface event.
        accumulate_volume_light_film(sample, rgb, false);
    };
}

} // namespace psycles::render::detail
