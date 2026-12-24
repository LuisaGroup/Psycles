#include <psycles/render/volumes/volume_phase_set.h>

#include <algorithm>

#include <psycles/render/volumes/volume_phase.h>
#include <psycles/render/shaders/context/shader.h>

#include "../../platform/expression.h"

#include <luisa/dsl/sugar.h>

namespace psycles::render {

template<typename T>
void VolumePhaseSet::Channel<T>::initialize(
    std::size_t capacity, Expr<T> first) noexcept {
    if (capacity <= 2u) {
        registers.reserve(capacity);
        registers.emplace_back(first);
        if (capacity == 2u) { registers.emplace_back(T{}); }
    } else {
        local.emplace(capacity);
        local->write(0u, first);
    }
}

template<typename T>
luisa::compute::Var<T> VolumePhaseSet::Channel<T>::read(
    Expr<std::uint32_t> index) const noexcept {
    if (local) { return local->read(index); }
    if (registers.size() == 1u) { return registers[0u]; }
    if (const auto i = platform::try_const_uint(index)) {
        return registers[*i == 1u ? 1u : 0u];
    }
    return select(registers[0u], registers[1u], index == 1u);
}

template<typename T>
void VolumePhaseSet::Channel<T>::write(
    Expr<std::uint32_t> index, Expr<T> value) noexcept {
    if (local) {
        local->write(index, value);
    } else if (registers.size() == 1u) {
        registers[0u] = value;
    } else if (const auto i = platform::try_const_uint(index)) {
        if (*i < 2u) { registers[*i] = value; }
    } else {
        registers[0u] = select(registers[0u], value, index == 0u);
        registers[1u] = select(registers[1u], value, index == 1u);
    }
}

VolumePhaseSet::VolumePhaseSet(std::size_t capacity) noexcept
    : _capacity{std::max(capacity, std::size_t{1u})},
      _count{0u},
      _allocated{0u} {
    _types.initialize(_capacity, static_cast<std::uint32_t>(
        cycles_volume_phase::Type::henyey_greenstein));
    _parameters.initialize(_capacity, make_float4(0.0f));
    _weights.initialize(_capacity, make_float4(0.0f));
}

void VolumePhaseSet::add(
    const cycles_volume_phase::Closure &phase,
    Float3 weight) noexcept {
    const auto allocated =
        max(weight, make_float3(0.0f));
    const auto closure_sample_weight =
        abs(
            (allocated.x +
             allocated.y +
             allocated.z) /
            3.0f);
    const auto active =
        (closure_sample_weight > 0.0f) &
        (_allocated <
         static_cast<std::uint32_t>(_capacity));
    $if(active) {
        _types.write(
            _count,
            static_cast<std::uint32_t>(
                phase.type));
        _parameters.write(
            _count,
            make_float4(phase.parameters, 0.0f));
        _weights.write(
            _count,
            make_float4(
                allocated,
                closure_sample_weight));
        _count += 1u;
        _allocated += 1u;
    };
}

void VolumePhaseSet::copy_from(const cycles_svm::ClosurePool &closures) noexcept {
    namespace abi = compiler::cycles_svm;
    _count = 0u;
    const auto maximum = static_cast<unsigned>(
        std::min(_capacity, std::size_t{maximum_volume_phase_closures}));
    UInt i = 0u;
    $while((i < closures.count()) & (_count < maximum)) {
        const auto from = closures.volume_common(i);
        const auto scatter =
            (from.type >= static_cast<unsigned>(abi::CLOSURE_VOLUME_HENYEY_GREENSTEIN_ID)) &
            (from.type <= static_cast<unsigned>(abi::CLOSURE_VOLUME_DRAINE_ID));
        $if(scatter) {
            _types.write(_count, from.type);
            _parameters.write(_count, make_float4(closures.volume_phase_parameters(i), 0.0f));
            _weights.write(_count, make_float4(from.weight, from.sample_weight));
            _count += 1u;
        };
        i += 1u;
    };
    _allocated = _count;
}

UInt VolumePhaseSet::count() const noexcept {
    return _count;
}

VolumePhaseEntry VolumePhaseSet::entry(
    UInt index) const noexcept {
    const auto valid = index < _count;
    UInt safe_index = 0u;
    if (_capacity > 1u) {
        safe_index = select(
            0u, index, valid);
    }
    const auto type = _types.read(safe_index);
    const auto parameters =
        _parameters.read(safe_index);
    const auto weight = _weights.read(safe_index);
    return {
        .type = select(0u, type, valid),
        .parameters = select(
            make_float3(0.0f),
            parameters.xyz(),
            valid),
        .weight = select(
            make_float3(0.0f),
            weight.xyz(),
            valid),
        .sample_weight =
            select(0.0f, weight.w, valid),
        .valid = valid};
}

void VolumePhaseSet::merge_equal() noexcept {
    // A one-slot phase set can never contain two entries to merge.
    if (_capacity <= 1u) {
        return;
    }
    UInt first = 0u;
    $while(first < _count) {
        UInt candidate = first + 1u;
        $while(candidate < _count) {
            const auto first_type =
                _types.read(first);
            const auto candidate_type =
                _types.read(candidate);
            const auto first_parameters =
                _parameters.read(first);
            const auto candidate_parameters =
                _parameters.read(candidate);
            const auto equal =
                (first_type == candidate_type) &
                all(
                    first_parameters.xyz() ==
                    candidate_parameters.xyz());
            $if(equal) {
                _weights.write(
                    first,
                    _weights.read(first) +
                        _weights.read(candidate));
                UInt shifted = candidate;
                $while(shifted + 1u < _count) {
                    _types.write(
                        shifted,
                        _types.read(shifted + 1u));
                    _parameters.write(
                        shifted,
                        _parameters.read(
                            shifted + 1u));
                    _weights.write(
                        shifted,
                        _weights.read(
                            shifted + 1u));
                    shifted += 1u;
                };
                _count -= 1u;
            }
            $else {
                candidate += 1u;
            };
        };
        first += 1u;
    };
}

void VolumePhaseSet::truncate(
    std::uint32_t maximum) noexcept {
    if (maximum >= _capacity) {
        return;
    }
    _count = min(_count, maximum);
}

VolumePhaseSetEvaluation VolumePhaseSet::evaluate(
    Float3 axis,
    Float3 outgoing) const noexcept {
    return evaluate_mixture(dot(axis, outgoing));
}

VolumePhaseSetEvaluation VolumePhaseSet::evaluate_mixture(
    Float cosine, const SampledComponent *sampled) const noexcept {
    // HG inversion and the direction dot product can round past either pole.
    // Keep the other lobes' denominators in their physical domain.
    const Float cos_theta = clamp(cosine, -1.0f, 1.0f);
    if (_capacity == 1u && sampled == nullptr) {
        Float weighted_pdf = 0.0f;
        Float total_sample_weight = 0.0f;
        $if(_count > 0u) {
            const auto sample_weight = _weights.registers[0u].w;
            const auto pdf = cycles_volume_phase::evaluate(
                _types.registers[0u], _parameters.registers[0u].xyz(), cos_theta);
            weighted_pdf = pdf * sample_weight;
            total_sample_weight = sample_weight;
        };
        const auto valid = total_sample_weight > 0.0f;
        Float mixture_pdf = 0.0f;
        $if(valid) { mixture_pdf = weighted_pdf / total_sample_weight; };
        return {
            .value = mixture_pdf,
            .pdf = mixture_pdf,
            .sample_weight = total_sample_weight,
            .valid = valid};
    }
    Float weighted_pdf = 0.0f;
    Float total_sample_weight = 0.0f;
    // Preserve the sampled component's original cosine precision (Cycles #161678).
    // Only the other components need evaluation at the outgoing direction.
    if (sampled) {
        total_sample_weight = _weights.read(sampled->index).w;
        weighted_pdf = sampled->pdf * total_sample_weight;
    }
    $for(index, _count) {
        if (sampled) {
            $if(index == sampled->index) { $continue; };
        }
        const auto sample_weight = _weights.read(index).w;
        const auto pdf = cycles_volume_phase::evaluate(
            _types.read(index), _parameters.read(index).xyz(), cos_theta);
        weighted_pdf += pdf * sample_weight;
        total_sample_weight += sample_weight;
    };
    const auto valid = total_sample_weight > 0.0f;
    Float mixture_pdf = 0.0f;
    $if(valid) { mixture_pdf = weighted_pdf / total_sample_weight; };
    // All supported phase functions sample their normalized value directly.
    return {
        .value = mixture_pdf,
        .pdf = mixture_pdf,
        .sample_weight = total_sample_weight,
        .valid = valid};
}

VolumePhaseSetSample VolumePhaseSet::sample(
    Float3 axis,
    Float2 random) const noexcept {
    UInt selected = 0u;
    Float rescaled = random.x;
    const auto has_closure = _count > 0u;
    if (_capacity > 1u) {
        Float sum = 0.0f;
        $if(has_closure) {
            sum = _weights.read(0u).w;
            UInt index = 1u;
            $while(index < _count) {
                const auto sample_weight =
                    _weights.read(index).w;
                sum += sample_weight;
                const auto threshold =
                    sample_weight / sum;
                $if(rescaled < threshold) {
                    selected = index;
                    rescaled /= threshold;
                }
                $else {
                    rescaled =
                        (rescaled - threshold) /
                        (1.0f - threshold);
                };
                index += 1u;
            };
        };
    };
    UInt safe_selected = 0u;
    if (_capacity > 1u) {
        safe_selected = select(
            0u, selected, has_closure);
    }
    const auto type = _types.read(safe_selected);
    const auto parameters =
        _parameters.read(safe_selected).xyz();
    const auto phase_sample =
        cycles_volume_phase::sample(
            type,
            parameters,
            axis,
            make_float2(rescaled, random.y));
    const auto valid =
        has_closure &
        (phase_sample.pdf > 0.0f);
    Float pdf = select(0.0f, phase_sample.pdf, valid);
    if (_capacity > 1u) {
        $if(valid & (_count > 1u)) {
            const SampledComponent sampled{selected, phase_sample.pdf};
            pdf = evaluate_mixture(dot(axis, phase_sample.direction), &sampled).pdf;
        };
    }
    return {
        .direction = select(
            axis,
            phase_sample.direction,
            valid),
        .pdf = pdf,
        .sampled_roughness = select(
            1.0f,
            cycles_volume_phase::sampled_roughness(
                type, parameters),
            valid),
        .selection_rescaled = rescaled,
        .closure_index = selected,
        .closure_type = type,
        .valid = valid};
}

}// namespace psycles::render
