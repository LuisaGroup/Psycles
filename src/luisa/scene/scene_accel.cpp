#include "scene_accel.h"

#include <algorithm>
#include <charconv>
#include <cstdlib>
#include <limits>
#include <string_view>
#include <luisa/dsl/sugar.h>

namespace psycles::luisa_backend::detail {
using namespace luisa::compute;

std::uint64_t instance_buffer_limit() noexcept {
    // Keep byte offsets representable in a signed 32-bit address calculation.
    // Heap headroom is not a guarantee that one allocation may span the heap.
    constexpr std::uint64_t portable = std::numeric_limits<std::int32_t>::max();
    if (const char *p = std::getenv("PSYCLES_INSTANCE_BUFFER_LIMIT_BYTES")) {
        const auto end = p + std::string_view{p}.size();
        std::uint64_t value{};
        const auto result = std::from_chars(p, end, value);
        if (result.ec == std::errc{} && result.ptr == end && value > 0u) {
            return std::min(portable, value);
        }
    }
    return portable;
}

void SceneAccel::initialize(Device &device, std::size_t count,
                            const AccelOption &options,
                            std::uint64_t byte_limit) noexcept {
    _size = 0u;
    _banks.clear();
    const auto n = std::max(count, std::size_t{1u});
    // The native update record uses a 24-bit instance slot. Keep ranges
    // contiguous so local IDs can be recovered without an indirection table.
    _capacity = std::min<std::size_t>(n, 1u << 24u);
    const auto fast_trace = options.hint == AccelOption::UsageHint::FAST_TRACE;
    for (;;) {
        const auto sizes = Accel::query_dynamic_sizes(
            device, static_cast<std::uint32_t>(_capacity), false, fast_trace, options.allow_update);
        const auto largest = std::max({sizes.storage_bytes, sizes.build_scratch_bytes,
                                       sizes.update_scratch_bytes, std::uint64_t{64} * _capacity});
        if (largest <= byte_limit || _capacity == 1u) {
            if (_capacity < n) {
                LUISA_INFO("Scene TLAS: instances={} capacity={} max_storage={} max_scratch={} buffer_limit={}",
                           n, _capacity, sizes.storage_bytes, sizes.build_scratch_bytes, byte_limit);
            }
            break;
        }
        _capacity = (_capacity + 1u) / 2u;
    }
    const auto banks = 1u + (n - 1u) / _capacity;
    _banks.reserve(banks);
    for (std::size_t i = 0u; i < banks; ++i) {
        _banks.emplace_back(device.create_accel(options));
    }
}

void SceneAccel::build_all(Stream &stream, Native::BuildRequest request) noexcept {
    bool pending = false;
    for (auto &bank : _banks) {
        if (!bank.dirty()) { continue; }
        // Reuse the build scratch high-water mark across large TLAS builds.
        if (pending) { stream << synchronize(); }
        stream << bank.build(request);
        pending = true;
    }
}

void SceneAccel::append_rebuilds(CommandList &cmds) noexcept {
    for (auto &bank : _banks) {
        if (bank.dirty()) { cmds << bank.build(Native::BuildRequest::FORCE_BUILD); }
    }
}

SceneAccel::Hit SceneAccel::Query::trace_bank(
    std::size_t bank, RayExpr ray, Bool *terminated) const noexcept {
    const auto first = static_cast<std::uint32_t>(bank * _scene._capacity);
    const auto surface = [&](SurfaceCandidate &candidate) noexcept {
        Surface view{candidate, first, terminated};
        _surface(view);
    };
    const auto procedural = [&](ProceduralCandidate &candidate) noexcept {
        Procedural view{candidate, first, terminated};
        _procedural(view);
    };
    const auto execute = [&](auto &&query) noexcept {
        if (_surface && _procedural) {
            return std::move(query).on_surface_candidate(surface)
                                   .on_procedural_candidate(procedural).trace();
        }
        if (_surface) { return std::move(query).on_surface_candidate(surface).trace(); }
        if (_procedural) { return std::move(query).on_procedural_candidate(procedural).trace(); }
        return query.trace();
    };
    const auto &accel = _scene._banks[bank];
    return _any ? execute(accel->traverse_any(ray, _options))
                : execute(accel->traverse(ray, _options));
}

SceneAccel::Hit SceneAccel::Query::trace() const noexcept {
    if (_scene._banks.size() == 1u) { return trace_bank(0u, _ray, nullptr); }
    Bool terminated = false;
    auto best = trace_bank(0u, _ray, &terminated);
    for (std::size_t i = 1u; i < _scene._banks.size(); ++i) {
        $if (!terminated & (!_any | best->miss())) {
            Var<Ray> probe = _ray;
            $if (!best->miss()) { probe->set_t_max(best->committed_ray_t); };
            auto hit = trace_bank(i, probe, &terminated);
            $if (!hit->miss() & (best->miss() | (hit->committed_ray_t < best->committed_ray_t))) {
                hit->inst += static_cast<std::uint32_t>(i * _scene._capacity);
                best = hit;
            };
        };
    }
    return best;
}

Var<SurfaceHit> SceneAccel::intersect(RayExpr ray, const Options &opts) const noexcept {
    auto best = _banks.front()->intersect(ray, opts);
    for (std::size_t i = 1u; i < _banks.size(); ++i) {
        Var<Ray> probe = ray;
        $if (!best->miss()) { probe->set_t_max(best->committed_ray_t); };
        auto hit = _banks[i]->intersect(probe, opts);
        $if (!hit->miss() & (best->miss() | (hit->committed_ray_t < best->committed_ray_t))) {
            hit->inst += static_cast<std::uint32_t>(i * _capacity);
            best = hit;
        };
    }
    return best;
}

Bool SceneAccel::intersect_any(RayExpr ray, const Options &opts) const noexcept {
    auto found = _banks.front()->intersect_any(ray, opts);
    for (std::size_t i = 1u; i < _banks.size(); ++i) {
        $if (!found) { found = _banks[i]->intersect_any(ray, opts); };
    }
    return found;
}

Float4x4 SceneAccel::instance_transform(Expr<luisa::uint> index) const noexcept {
    if (_banks.size() == 1u) { return _banks.front()->instance_transform(index); }
    Float4x4 result;
    for (std::size_t i = 0u; i < _banks.size(); ++i) {
        const auto base = static_cast<std::uint32_t>(i * _capacity);
        const UInt local = index - base;
        $if (local < static_cast<std::uint32_t>(_banks[i].size())) {
            result = _banks[i]->instance_transform(local);
        };
    }
    return result;
}

}// namespace psycles::luisa_backend::detail
