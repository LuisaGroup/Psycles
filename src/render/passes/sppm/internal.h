#pragma once

#include "pass.h"
#include "../../../luisa/path_kernel_builder.h"
#include "../../../luisa/path_kernel_executor.h"

#include <array>

namespace psycles::luisa_backend::detail {

// Incoming direction points from the receiver towards the caster. The flux
// includes the inverse light, direction and area densities, but not the
// receiver BSDF, the gathering area or the number of emitted photons.
// Position and object identity live in separate contiguous hot float4 arrays
// indexed by CSR cell order so failed distance/receiver checks never fetch
// cold payload words.
struct SppmPhotonCold {
    // The w component stores cycles_shader_flags bit pattern, with no float rounding.
    luisa::float4 incoming_flags{};
    luisa::float4 normal_pad{};
    luisa::float4 flux{};
    // Transmission, reflection, transparent depth and source light.
    luisa::uint4 path{};
};

static_assert(sizeof(SppmPhotonCold) == 64u);

// Track-length samples store the incident flux times the reciprocal
// distance PDF. The medium's scattering coefficient belongs to the eye path.
// Position and medium key word live in separate contiguous hot float4 arrays.
struct SppmVolumePhotonCold {
    luisa::float4 incoming_pad{};
    luisa::float4 flux{};
    // Transmission, reflection, transparent depth and high word of the medium key.
    luisa::uint4 path{};
};
static_assert(sizeof(SppmVolumePhotonCold) == 48u);

} // namespace psycles::luisa_backend::detail

LUISA_STRUCT(psycles::luisa_backend::detail::SppmPhotonCold, incoming_flags,
             normal_pad, flux, path){};

LUISA_STRUCT(psycles::luisa_backend::detail::SppmVolumePhotonCold,
             incoming_pad, flux, path){};

namespace psycles::luisa_backend::detail {

class CausticPhotonMap final : public SppmPass {
    static constexpr std::uint32_t kGuidingBlockTris = 64u;
    static constexpr std::uint32_t kGuidingSuperBlocks = 256u;
    static constexpr std::uint32_t kCsrScanBlock = 256u;
    enum Counter : unsigned {
        retry, refracted, found_receiver, deposited, reflected, multi, visible,
        gathers, merged, unsupported, volume_through, volume_points, volume_stored,
        volume_visible, volume_gathers, volume_merged, volume_attenuated, volume_multi, counter_count
    };
    struct GuidingDomainBuffers {
        Buffer<luisa::uint> photon_block;
        Buffer<luisa::uint> block_hits;
        Buffer<luisa::uint> block_emitted;
        Buffer<luisa::uint> domain_counts;
        Buffer<float> block_ema;
        Buffer<float> block_weight;
        Buffer<float> super_ema;
        Buffer<float> super_cdf;
        Buffer<float> block_cdf;
        Buffer<float> block_prob;
        Buffer<luisa::float4> totals;
    };
    using EmitShader = Shader1D<RenderKernelParameters, luisa::uint,
                                Buffer<luisa::uint>, Buffer<luisa::float2>, luisa::uint,
                                Buffer<luisa::uint>, Buffer<luisa::uint>, luisa::uint,
                                luisa::uint, luisa::uint, luisa::uint>;
    std::shared_ptr<LuisaSceneData> _scene;
    contract::SppmConfig _settings;
    std::uint32_t _photons;
    std::uint32_t _hash_mask;
    std::uint32_t _scan_block_count;
    std::uint32_t _ris_candidates;
    std::uint32_t _block_count{0u};
    std::uint32_t _super_count{0u};
    bool _needs_clear{true};
    bool _prior_initialized{false};
    std::optional<Buffer<luisa::float4>> _radiance;
    std::optional<Buffer<luisa::float4>> _volume_radiance;
    std::optional<Buffer<luisa::uint>> _volume_cell_offsets;
    std::optional<Buffer<luisa::float4>> _volume_sorted_hot;
    std::optional<Buffer<luisa::uint>> _volume_sorted_id;
    std::optional<Buffer<SppmVolumePhotonCold>> _volume_records;
    std::optional<Buffer<float>> _prior_weights;
    std::optional<Buffer<float>> _super_prior;
    std::optional<Buffer<luisa::uint2>> _caster_tri_cache;
    std::array<std::optional<GuidingDomainBuffers>, 2u> _guiding{};
    Buffer<luisa::float2> _progress;
    Buffer<luisa::uint> _matches;
    Buffer<luisa::uint> _cell_offsets;
    Buffer<luisa::float4> _sorted_hot;
    Buffer<luisa::uint> _sorted_id;
    Buffer<SppmPhotonCold> _records;
    Buffer<luisa::uint> _unsorted_cell;
    Buffer<luisa::float4> _unsorted_hot;
    Buffer<luisa::uint> _cell_counts;
    Buffer<luisa::uint> _scan_block_sums;
    Buffer<luisa::uint> _counters;
    Buffer<luisa::uint> _retry_a;
    Buffer<luisa::uint> _retry_b;
    Buffer<luisa::uint> _lights;
    Buffer<luisa::float2> _light_meta;
    std::vector<luisa::uint> _light_indices;
    Shader1D<luisa::uint> _clear;
    Shader1D<> _clear_domain_scratch;
    Shader1D<> _clear_retry;
    Shader1D<Buffer<luisa::uint>> _csr_scan_blocks;
    Shader1D<Buffer<luisa::uint>> _csr_scan_tops;
    Shader1D<Buffer<luisa::uint>> _csr_add_offsets;
    Shader1D<Buffer<luisa::float4>, Buffer<luisa::uint>> _csr_scatter;
    EmitShader _emit;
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
    [[nodiscard]] const Buffer<luisa::float4> *radiance(bool volume) const noexcept override {
        const auto &film = volume ? _volume_radiance : _radiance;
        return film ? &*film : nullptr;
    }
    void gather(DirectLightingContext &lighting) const noexcept override;
    void gather_volume(PathSampleContext &sample, Float3 position,
                       const VolumePhaseSet &phases) const noexcept override;
    void render(const PathKernelExecutor &executor, Stream &stream,
                const PathKernelDispatch &dispatch, bool reset_film) override;
};

} // namespace psycles::luisa_backend::detail
