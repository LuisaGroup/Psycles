#pragma once

#if !defined(PSYCLES_WITH_LUISA)
#error "Include <psycles/render/volumes/volume_phase_set.h> through the Psycles::luisa target."
#endif

#include <cstddef>
#include <cstdint>
#include <optional>

#include <psycles/render/volumes/volume_phase.h>
#include <psycles/render/surfaces/surface.h>

#include <luisa/core/stl/vector.h>
#include <luisa/dsl/local.h>

namespace psycles::luisa_backend {

namespace cycles_svm { class ClosurePool; }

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

// Device-local closure array built through the host-stage
// VolumePhaseCollector interface. Capacity is a scene/JIT-stage value: common
// one-phase shaders do not pay for Cycles' global maximum, while complex
// graphs can retain every closure until the explicit merge/truncate step.
class VolumePhaseSet final : public VolumePhaseCollector {

  private:
    std::size_t _capacity;
    std::optional<luisa::compute::Local<luisa::uint>> _types;
    std::optional<luisa::compute::Local<luisa::float4>> _parameters;
    std::optional<luisa::compute::Local<luisa::float4>> _weights;
    // Capacity <= 2 keeps every slot in SSA registers (never constructing a
    // Local<T>, which would force an alloca/lmem allocation in XIR even when
    // only constant/DirectJit indices are used). Capacity > 2 retains the
    // dynamically indexed Local<T> arrays for arbitrary phase graphs.
    luisa::vector<UInt> _ssa_types;
    luisa::vector<Float4> _ssa_parameters;
    luisa::vector<Float4> _ssa_weights;
    UInt _count;
    UInt _allocated;

    [[nodiscard]] UInt _read_type(
        Expr<std::uint32_t> index) const noexcept;
    void _write_type(
        Expr<std::uint32_t> index,
        Expr<std::uint32_t> type) noexcept;
    [[nodiscard]] Float4 _read_parameters(
        Expr<std::uint32_t> index) const noexcept;
    void _write_parameters(
        Expr<std::uint32_t> index,
        Expr<luisa::float4> parameters) noexcept;
    [[nodiscard]] Float4 _read_weights(
        Expr<std::uint32_t> index) const noexcept;
    void _write_weights(
        Expr<std::uint32_t> index,
        Expr<luisa::float4> weights) noexcept;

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
        const cycles_volume_phase::Closure &phase,
        Float3 weight) noexcept override;

    // Cycles volume_shader_copy_phases. Copy the already allocated, merged
    // active prefix; never clamp/reallocate weights or recompute sample_weight.
    void copy_from(const cycles_svm::ClosurePool &closures) noexcept;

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

}// namespace psycles::luisa_backend
