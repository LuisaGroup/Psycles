#pragma once

#include <luisa/dsl/syntax.h>
#include <luisa/runtime/buffer.h>
#include <luisa/runtime/stream.h>
#include <cstdint>
#include <memory>

namespace psycles::render {
class VolumePhaseSet;
}
namespace psycles::render::detail {

struct PathKernelConfig;
struct PathKernelExecutorConfig;
struct PathKernelDispatch;
struct DirectLightingContext;
struct PathSampleContext;
class PathKernelExecutor;

// The photon domain is rebuilt before a camera iteration. Pixel radii and
// effective counts live for the same interval as the accumulated film.
class PhotonMap {
public:
    virtual ~PhotonMap() noexcept = default;
    [[nodiscard]] virtual std::uint64_t storage_bytes() const noexcept = 0;
    [[nodiscard]] virtual const luisa::compute::Buffer<luisa::float4> *
    radiance(bool volume) const noexcept = 0;
    virtual void gather_volume(PathSampleContext &sample,
                               luisa::compute::Float3 position,
                               const VolumePhaseSet &phases) const noexcept = 0;
    virtual void gather(DirectLightingContext &lighting) const noexcept = 0;
    virtual void render(const PathKernelExecutor &executor,
                        luisa::compute::Stream &stream,
                        const PathKernelDispatch &dispatch,
                        bool reset_film) = 0;
};

[[nodiscard]] std::shared_ptr<PhotonMap> make_caustic_photon_map(
    const PathKernelConfig &path, const PathKernelExecutorConfig &options,
    bool record_pass, bool record_volume);

} // namespace psycles::render::detail
