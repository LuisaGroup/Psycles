#include "random.h"
#include <psycles/render/integrators/transport/dimensions.h>

#include <psycles/render/samplers/address.h>

#include <utility>

namespace psycles::render::detail {

UInt PathVolumeTrackingRandomSource::_dimension(
    UInt rng_offset,
    std::uint32_t dimension) const noexcept {
    return samplers::path_state_dimension(
        rng_offset,
        dimension);
}

PathVolumeTrackingRandomSource::
    PathVolumeTrackingRandomSource(
        const SamplerInstance &sampler,
        UInt sample_index,
        UInt rng_hash) noexcept
    : _sampler{sampler},
      _sample_index{
          std::move(sample_index)},
      _rng_hash{std::move(rng_hash)} {}

Float PathVolumeTrackingRandomSource::
    scatter_distance(
        UInt rng_offset)
        const noexcept {
    return _sampler.sample_1d(
        _sample_index,
        _rng_hash,
        _dimension(
            rng_offset,
            psycles::render::integrators::transport::volume_scatter_distance_dimension));
}

Float PathVolumeTrackingRandomSource::shade_offset(
    UInt rng_offset)
    const noexcept {
    return _sampler.sample_2d(
               _sample_index,
               _rng_hash,
               _dimension(
                   rng_offset,
                   psycles::render::integrators::transport::volume_shade_offset_dimension))
        .y;
}

Float PathVolumeTrackingRandomSource::
    expansion_order(
        UInt rng_offset)
        const noexcept {
    return psycles::render::integrators::transport::volume_expansion_order(
        _sample_index, rng_offset,
        [&](const auto &sample, auto hash, const auto &offset, auto dimension) {
            return _sampler.sample_1d(sample, hash, _dimension(offset, dimension));
        });
}

Float PathVolumeTrackingRandomSource::
    transmittance_shade_offset(
        UInt rng_offset)
        const noexcept {
    return _sampler.sample_1d(
        _sample_index,
        _rng_hash,
        _dimension(
            rng_offset,
            psycles::render::integrators::transport::volume_shade_offset_dimension));
}

}// namespace psycles::render::detail
