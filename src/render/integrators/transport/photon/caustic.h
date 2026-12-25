#pragma once

#include "buffers.h"
#include "map.h"
#include "../../../schedule/builder.h"
#include "../../../schedule/executor.h"
#include "../../../schedule/coro/subpath_program.h"

#include <memory>
#include <optional>
#include <vector>

namespace psycles::render::detail {

class CausticPhotonMap : public PhotonMap {
    using Counter = photon::Buffers::Counter;
    using enum photon::Buffers::Counter;
    using GuidingDomainBuffers = photon::Buffers::GuidingDomainBuffers;
    static constexpr std::uint32_t max_replays = 256u;
    using PhotonProgram = scheduler::SubpathProgram<
        RenderKernelParameters, luisa::uint, Buffer<luisa::uint>, Buffer<luisa::float2>,
        luisa::uint, luisa::uint, luisa::uint>;
    using EmitShader = Shader1D<RenderKernelParameters, luisa::uint,
                                Buffer<luisa::uint>, Buffer<luisa::float2>, luisa::uint,
                                Buffer<luisa::uint>, Buffer<luisa::uint>, luisa::uint,
                                luisa::uint, luisa::uint, luisa::uint>;
    std::shared_ptr<SceneData> _scene;
    scene::SppmConfig _settings;
    photon::Buffers _buffers;
    std::uint32_t _ris_candidates;
    bool _needs_clear{true};
    bool _prior_initialized{false};
    std::vector<luisa::uint> _light_indices;
    Shader1D<luisa::uint> _clear;
    Shader1D<> _clear_domain_scratch;
    Shader1D<> _clear_retry;
    Shader1D<Buffer<luisa::uint>> _csr_scan_blocks;
    Shader1D<Buffer<luisa::uint>> _csr_scan_tops;
    Shader1D<Buffer<luisa::uint>> _csr_add_offsets;
    Shader1D<Buffer<luisa::float4>, Buffer<luisa::uint>> _csr_scatter;
    EmitShader _emit;
    std::optional<PhotonProgram> _staged;
    std::optional<Shader1D<RenderKernelParameters>> _init_prior;
    std::optional<Shader1D<Buffer<float>, Buffer<float>, Buffer<luisa::uint>, Buffer<luisa::uint>, Buffer<luisa::uint>, Buffer<float>, luisa::uint>> _reduce_blocks;
    std::optional<Shader1D<Buffer<float>, Buffer<float>, Buffer<luisa::float4>, Buffer<luisa::uint>, luisa::uint>> _build_super_cdf;
    std::optional<Shader1D<Buffer<float>, Buffer<float>, Buffer<float>, Buffer<float>>> _build_block_cdfs;

    [[nodiscard]] UInt hash_cell(luisa::compute::Int3 xyz) const noexcept;
    [[nodiscard]] luisa::compute::Int3 cell(Float3 p) const noexcept;
    [[nodiscard]] Float volume_radius(UInt iteration) const noexcept;
    [[nodiscard]] luisa::compute::Int3 volume_cell(Float3 p, Float radius) const noexcept;
    void count(Counter i, UInt n = 1u) const noexcept;
    void count_active(Counter i, const Bool &pred) const noexcept;
    [[nodiscard]] Float3 photon_radiance(PathSampleContext &sample,
                                         const SampledSpectrum &flux) const noexcept;
    [[nodiscard]] Bool within_depth(const PathSampleContext &sample,
                                    luisa::compute::UInt4 depth) const noexcept;
    void build_domain_csr(Stream &stream, unsigned domain);
    void compile_emitter(const PathKernelConfig &path,
                         const PathKernelExecutorConfig &options);
    void compile_guiding_kernels(const PathKernelConfig &path,
                                 const PathKernelExecutorConfig &options);
    void update_guiding_cdfs(Stream &stream, const RenderKernelParameters &parameters, bool reset);
    void select_emitters(Stream &stream);
public:
    CausticPhotonMap(const PathKernelConfig &path, const PathKernelExecutorConfig &options,
                     bool record_pass, bool record_volume);
    [[nodiscard]] std::uint64_t storage_bytes() const noexcept override {
        const auto frames = _staged ? scheduler::SubpathFrames::live_bytes(
            _staged->capacity(), _staged->frame_bytes()) : 0u;
        return _buffers.plan().current + frames;
    }
    [[nodiscard]] const Buffer<luisa::float4> *radiance(bool volume) const noexcept override {
        const auto &film = volume ? _buffers.volume_radiance : _buffers.radiance;
        return film ? &*film : nullptr;
    }
    void gather(DirectLightingContext &lighting) const noexcept override;
    void gather_volume(PathSampleContext &sample, Float3 position,
                       const VolumePhaseSet &phases) const noexcept override;
protected:
    struct Replays { std::uint32_t surface, volume; };
    [[nodiscard]] Replays build(Stream &stream, const PathKernelDispatch &camera, bool reset_film);
    void report(Stream &stream, const PathKernelDispatch &camera, Replays replays);
};

} // namespace psycles::render::detail
