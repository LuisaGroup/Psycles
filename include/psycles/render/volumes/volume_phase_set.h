#pragma once

#if !defined(PSYCLES_WITH_LUISA)
#error "Include <psycles/render/volumes/volume_phase_set.h> through the Psycles::luisa target."
#endif

#include <cstddef>
#include <cstdint>
#include <optional>

#include <psycles/render/volumes/volume_phase.h>
#include <psycles/platform/device_types.h>

#include <luisa/core/stl/vector.h>
#include <luisa/dsl/local.h>

namespace psycles::render {

using namespace platform::device_types;

namespace shaders { class ClosurePool; }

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
        const volumes::phase::Closure &phase,
        Float3 weight) noexcept;

    // Cycles volume_shader_copy_phases. Copy the already allocated, merged
    // active prefix; never clamp/reallocate weights or recompute sample_weight.
    void copy_from(const shaders::ClosurePool &closures) noexcept;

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
