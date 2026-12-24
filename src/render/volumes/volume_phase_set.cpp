#include <psycles/render/volumes/volume_phase_set.h>

#include <algorithm>

#include <psycles/render/volumes/volume_phase.h>
#include <psycles/render/shaders/context/shader.h>

#include "../shaders/context/evaluation.h"

#include <luisa/dsl/sugar.h>

namespace psycles::luisa_backend {

UInt VolumePhaseSet::_read_type(
    Expr<std::uint32_t> index) const noexcept {
    if (_capacity == 1u) {
        return _ssa_types[0u];
    }
    if (_capacity == 2u) {
        if (const auto c = cycles_svm::detail::try_const_uint(index)) {
            return _ssa_types[*c == 1u ? 1u : 0u];
        }
        UInt result = _ssa_types[0u];
        result = select(result, _ssa_types[1u], index == 1u);
        return result;
    }
    return (*_types).read(index);
}

void VolumePhaseSet::_write_type(
    Expr<std::uint32_t> index,
    Expr<std::uint32_t> type) noexcept {
    if (_capacity == 1u) {
        _ssa_types[0u] = type;
        return;
    }
    if (_capacity == 2u) {
        if (const auto c = cycles_svm::detail::try_const_uint(index)) {
            if (*c < 2u) {
                _ssa_types[*c] = type;
            }
            return;
        }
        _ssa_types[0u] = select(_ssa_types[0u], type, index == 0u);
        _ssa_types[1u] = select(_ssa_types[1u], type, index == 1u);
        return;
    }
    (*_types).write(index, type);
}

Float4 VolumePhaseSet::_read_parameters(
    Expr<std::uint32_t> index) const noexcept {
    if (_capacity == 1u) {
        return _ssa_parameters[0u];
    }
    if (_capacity == 2u) {
        if (const auto c = cycles_svm::detail::try_const_uint(index)) {
            return _ssa_parameters[*c == 1u ? 1u : 0u];
        }
        Float4 result = _ssa_parameters[0u];
        result = select(result, _ssa_parameters[1u], index == 1u);
        return result;
    }
    return (*_parameters).read(index);
}

void VolumePhaseSet::_write_parameters(
    Expr<std::uint32_t> index,
    Expr<luisa::float4> parameters) noexcept {
    if (_capacity == 1u) {
        _ssa_parameters[0u] = parameters;
        return;
    }
    if (_capacity == 2u) {
        if (const auto c = cycles_svm::detail::try_const_uint(index)) {
            if (*c < 2u) {
                _ssa_parameters[*c] = parameters;
            }
            return;
        }
        _ssa_parameters[0u] =
            select(_ssa_parameters[0u], parameters, index == 0u);
        _ssa_parameters[1u] =
            select(_ssa_parameters[1u], parameters, index == 1u);
        return;
    }
    (*_parameters).write(index, parameters);
}

Float4 VolumePhaseSet::_read_weights(
    Expr<std::uint32_t> index) const noexcept {
    if (_capacity == 1u) {
        return _ssa_weights[0u];
    }
    if (_capacity == 2u) {
        if (const auto c = cycles_svm::detail::try_const_uint(index)) {
            return _ssa_weights[*c == 1u ? 1u : 0u];
        }
        Float4 result = _ssa_weights[0u];
        result = select(result, _ssa_weights[1u], index == 1u);
        return result;
    }
    return (*_weights).read(index);
}

void VolumePhaseSet::_write_weights(
    Expr<std::uint32_t> index,
    Expr<luisa::float4> weights) noexcept {
    if (_capacity == 1u) {
        _ssa_weights[0u] = weights;
        return;
    }
    if (_capacity == 2u) {
        if (const auto c = cycles_svm::detail::try_const_uint(index)) {
            if (*c < 2u) {
                _ssa_weights[*c] = weights;
            }
            return;
        }
        _ssa_weights[0u] =
            select(_ssa_weights[0u], weights, index == 0u);
        _ssa_weights[1u] =
            select(_ssa_weights[1u], weights, index == 1u);
        return;
    }
    (*_weights).write(index, weights);
}

VolumePhaseSet::VolumePhaseSet(
    std::size_t capacity) noexcept
    : _capacity{std::max(capacity, std::size_t{1u})},
      _count{0u},
      _allocated{0u} {
    const auto default_type =
        static_cast<std::uint32_t>(
            cycles_volume_phase::Type::
                henyey_greenstein);
    if (_capacity <= 2u) {
        _ssa_types.reserve(_capacity);
        _ssa_parameters.reserve(_capacity);
        _ssa_weights.reserve(_capacity);
        _ssa_types.emplace_back(default_type);
        _ssa_parameters.emplace_back(make_float4(0.0f));
        _ssa_weights.emplace_back(make_float4(0.0f));
        if (_capacity > 1u) {
            _ssa_types.emplace_back(0u);
            _ssa_parameters.emplace_back(make_float4(0.0f));
            _ssa_weights.emplace_back(make_float4(0.0f));
        }
        return;
    }
    _types.emplace(_capacity);
    _parameters.emplace(_capacity);
    _weights.emplace(_capacity);
    _types->write(0u, default_type);
    _parameters->write(0u, make_float4(0.0f));
    _weights->write(0u, make_float4(0.0f));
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
        _write_type(
            _count,
            static_cast<std::uint32_t>(
                phase.type));
        _write_parameters(
            _count,
            make_float4(phase.parameters, 0.0f));
        _write_weights(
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
            _write_type(_count, from.type);
            _write_parameters(_count, make_float4(closures.volume_phase_parameters(i), 0.0f));
            _write_weights(_count, make_float4(from.weight, from.sample_weight));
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
    const auto type = _read_type(safe_index);
    const auto parameters =
        _read_parameters(safe_index);
    const auto weight = _read_weights(safe_index);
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
                _read_type(first);
            const auto candidate_type =
                _read_type(candidate);
            const auto first_parameters =
                _read_parameters(first);
            const auto candidate_parameters =
                _read_parameters(candidate);
            const auto equal =
                (first_type == candidate_type) &
                all(
                    first_parameters.xyz() ==
                    candidate_parameters.xyz());
            $if(equal) {
                _write_weights(
                    first,
                    _read_weights(first) +
                        _read_weights(candidate));
                UInt shifted = candidate;
                $while(shifted + 1u < _count) {
                    _write_type(
                        shifted,
                        _read_type(shifted + 1u));
                    _write_parameters(
                        shifted,
                        _read_parameters(
                            shifted + 1u));
                    _write_weights(
                        shifted,
                        _read_weights(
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
            const auto sample_weight = _ssa_weights[0u].w;
            const auto pdf = cycles_volume_phase::evaluate(
                _ssa_types[0u], _ssa_parameters[0u].xyz(), cos_theta);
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
        total_sample_weight = _read_weights(sampled->index).w;
        weighted_pdf = sampled->pdf * total_sample_weight;
    }
    $for(index, _count) {
        if (sampled) {
            $if(index == sampled->index) { $continue; };
        }
        const auto sample_weight = _read_weights(index).w;
        const auto pdf = cycles_volume_phase::evaluate(
            _read_type(index), _read_parameters(index).xyz(), cos_theta);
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
            sum = _read_weights(0u).w;
            UInt index = 1u;
            $while(index < _count) {
                const auto sample_weight =
                    _read_weights(index).w;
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
    const auto type = _read_type(safe_selected);
    const auto parameters =
        _read_parameters(safe_selected).xyz();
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

}// namespace psycles::luisa_backend
