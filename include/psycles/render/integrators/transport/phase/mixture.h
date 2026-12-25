#pragma once

#if !defined(PSYCLES_WITH_LUISA)
#error "Include <psycles/render/integrators/transport/phase/mixture.h> through the Psycles::luisa target."
#endif

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <optional>

#include <psycles/render/integrators/transport/phase/distribution.h>
#include <psycles/core/device/types.h>

#include <luisa/core/stl/vector.h>
#include <luisa/dsl/local.h>
#include <luisa/dsl/sugar.h>

namespace psycles::render {

using namespace core::device::types;

inline constexpr std::uint32_t
    maximum_volume_phase_closures = 8u;

struct VolumePhaseEntry {
    UInt type;
    Float3 parameters;
    Float3 weight;
    Float sample_weight;
    Bool valid;
};

struct VolumePhaseSetEvaluation {
    Float value;
    Float pdf;
    Float sample_weight;
    Bool valid;
};

struct VolumePhaseSetSample {
    Float3 direction;
    // Marginal direction density for MIS, including all active closures.
    Float pdf;
    Float sampled_roughness;
    Float selection_rescaled;
    UInt closure_index;
    UInt closure_type;
    Bool valid;
};

// One-phase shaders need one slot. Complex graphs retain every phase
// until the explicit merge and truncation steps.
class VolumePhaseSet final {

  private:
    // A Local would force an alloca in XIR even for a single constant slot.
    // Decide the layout on the host, once per phase channel.
    template<typename T>
    struct Channel {
        std::optional<luisa::compute::Local<T>> local;
        luisa::vector<luisa::compute::Var<T>> registers;

        void initialize(std::size_t capacity, Expr<T> first) noexcept;
        [[nodiscard]] luisa::compute::Var<T> read(Expr<std::uint32_t> index) const noexcept;
        void write(Expr<std::uint32_t> index, Expr<T> value) noexcept;
    };

    std::size_t _capacity;
    Channel<luisa::uint> _types;
    Channel<luisa::float4> _parameters;
    Channel<luisa::float4> _weights;
    UInt _count;
    UInt _allocated;

    struct SampledComponent {
        Expr<std::uint32_t> index;
        Expr<float> pdf;
    };

    [[nodiscard]] VolumePhaseSetEvaluation evaluate_mixture(
        Float cosine, const SampledComponent *sampled = nullptr) const noexcept;

  public:
    explicit VolumePhaseSet(std::size_t capacity) noexcept;

    VolumePhaseSet(const VolumePhaseSet &) = delete;
    VolumePhaseSet(VolumePhaseSet &&) = delete;
    VolumePhaseSet &operator=(const VolumePhaseSet &) = delete;
    VolumePhaseSet &operator=(VolumePhaseSet &&) = delete;

    void add(
        const phase::Closure &phase,
        Float3 weight) noexcept;

    // Import an already merged prefix. The source emits at most one phase
    // per entry. Only read parameters for entries that actually carry a phase.
    // Keep sample weights verbatim, including after a merge.
    template<typename Read>
    void assign(Expr<std::uint32_t> size, Read read) noexcept {
        _count = 0u;
        const auto maximum = static_cast<unsigned>(
            std::min(_capacity, std::size_t{maximum_volume_phase_closures}));
        UInt i = 0u;
        $while((i < size) & (_count < maximum)) {
            read(i, [&](const auto &type, const auto &parameters,
                        const auto &weight, const auto &sample_weight) {
                _types.write(_count, type);
                _parameters.write(_count, make_float4(parameters, 0.0f));
                _weights.write(_count, make_float4(weight, sample_weight));
                _count += 1u;
            });
            i += 1u;
        };
        _allocated = _count;
    }

    [[nodiscard]] UInt count() const noexcept;
    [[nodiscard]] VolumePhaseEntry entry(
        UInt index) const noexcept;

    // Cycles merges after each stack entry. Equality is exact and closure
    // family-specific setup has already canonicalized unused parameters to
    // zero, so an exact three-component comparison matches
    // volume_phase_equal(). Merging compacts live storage but must not refund
    // the closure-allocation budget consumed by closure_alloc().
    void merge_equal() noexcept;

    void truncate(
        std::uint32_t maximum =
            maximum_volume_phase_closures) noexcept;

    [[nodiscard]] VolumePhaseSetEvaluation evaluate(
        Float3 axis,
        Float3 outgoing) const noexcept;

    [[nodiscard]] VolumePhaseSetSample sample(
        Float3 axis,
        Float2 random) const noexcept;
};

}// namespace psycles::render
