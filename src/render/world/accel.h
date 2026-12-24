#pragma once

#include <luisa/luisa-compute.h>
#include <cstddef>
#include <cstdint>
#include <type_traits>
#include <utility>
#include <vector>

namespace psycles::luisa_backend::detail {

// Per-buffer limit, independent of total heap capacity. Global instance and
// Cycles object indices remain stable when their device storage is split.
[[nodiscard]] std::uint64_t instance_buffer_limit() noexcept;

template<typename Candidate>
class SceneCandidate {
    Candidate &_candidate;
    std::uint32_t _first;
    luisa::compute::Bool *_terminated;

public:
    SceneCandidate(Candidate &candidate, std::uint32_t first,
                   luisa::compute::Bool *terminated) noexcept
        : _candidate{candidate}, _first{first}, _terminated{terminated} {}
    [[nodiscard]] auto hit() const noexcept {
        auto h = _candidate.hit();
        if (_first) { h->inst += _first; }
        return h;
    }
    [[nodiscard]] auto object_ray() const noexcept { return _candidate.object_ray(); }
    void commit() const noexcept
        requires std::is_same_v<Candidate, luisa::compute::SurfaceCandidate> {
        _candidate.commit();
    }
    void commit(luisa::compute::Expr<float> distance) const noexcept
        requires std::is_same_v<Candidate, luisa::compute::ProceduralCandidate> {
        _candidate.commit(distance);
    }
    void terminate() const noexcept {
        if (_terminated) { *_terminated = true; }
        _candidate.terminate();
    }
};

class SceneAccel {
    using Native = luisa::compute::Accel;
    using Ray = luisa::compute::Ray;
    using Options = luisa::compute::AccelTraceOptions;
    using Surface = SceneCandidate<luisa::compute::SurfaceCandidate>;
    using Procedural = SceneCandidate<luisa::compute::ProceduralCandidate>;
    using RayExpr = luisa::compute::Expr<Ray>;
    using Hit = luisa::compute::Var<luisa::compute::CommittedHit>;

    std::vector<Native> _banks;
    std::size_t _size{};
    std::size_t _capacity{~std::size_t{0}};

public:
    // These callbacks build DSL code. Each native query receives the same
    // logical ray, visibility and callbacks as in a single-acceleration scene.
    class Query {
        const SceneAccel &_scene;
        RayExpr _ray;
        Options _options;
        bool _any;
        luisa::function<void(Surface &)> _surface;
        luisa::function<void(Procedural &)> _procedural;
        [[nodiscard]] Hit trace_bank(std::size_t bank, RayExpr ray,
                                     luisa::compute::Bool *terminated) const noexcept;
    public:
        Query(const SceneAccel &scene, RayExpr ray, const Options &options, bool any) noexcept
            : _scene{scene}, _ray{ray}, _options{options}, _any{any} {}
        Query &on_surface_candidate(luisa::function<void(Surface &)> handler) noexcept {
            _surface = std::move(handler);
            return *this;
        }
        Query &on_procedural_candidate(luisa::function<void(Procedural &)> handler) noexcept {
            _procedural = std::move(handler);
            return *this;
        }
        [[nodiscard]] Hit trace() const noexcept;
    };

    void initialize(luisa::compute::Device &device, std::size_t count,
                    const luisa::compute::AccelOption &options,
                    std::uint64_t byte_limit = instance_buffer_limit()) noexcept;
    SceneAccel &operator=(Native single) noexcept {
        _banks.clear();
        _size = single ? single.size() : 0u;
        _capacity = ~std::size_t{0};
        if (single) { _banks.emplace_back(std::move(single)); }
        return *this;
    }
    [[nodiscard]] std::size_t size() const noexcept { return _size; }
    [[nodiscard]] std::size_t bank_count() const noexcept { return _banks.size(); }
    template<typename... Args>
    void emplace_back(Args &&...args) {
        _banks.at(_size / _capacity).emplace_back(std::forward<Args>(args)...);
        ++_size;
    }
    void set_mesh(std::size_t index, const luisa::compute::Mesh &m) noexcept {
        _banks.at(index / _capacity).set_mesh(index % _capacity, m);
    }
    void set_procedural_primitive(std::size_t index,
                                  const luisa::compute::ProceduralPrimitive &p) noexcept {
        _banks.at(index / _capacity).set_procedural_primitive(index % _capacity, p);
    }
    void set_transform_on_update(std::size_t index, luisa::float4x4 transform) noexcept {
        _banks.at(index / _capacity).set_transform_on_update(index % _capacity, transform);
    }
    [[nodiscard]] auto build() noexcept {
        LUISA_ASSERT(_banks.size() == 1u, "Use build_all() for a segmented scene.");
        return _banks.front().build();
    }
    void build_all(luisa::compute::Stream &stream, Native::BuildRequest request) noexcept;
    void append_rebuilds(luisa::compute::CommandList &cmds) noexcept;

    [[nodiscard]] const SceneAccel *operator->() const noexcept { return this; }
    [[nodiscard]] Query traverse(RayExpr ray, const Options &opts) const noexcept {
        return {*this, ray, opts, false};
    }
    [[nodiscard]] Query traverse_any(RayExpr ray, const Options &opts) const noexcept {
        return {*this, ray, opts, true};
    }
    [[nodiscard]] luisa::compute::Var<luisa::compute::SurfaceHit>
    intersect(RayExpr ray, const Options &opts) const noexcept;
    [[nodiscard]] luisa::compute::Bool
    intersect_any(RayExpr ray, const Options &opts) const noexcept;
    [[nodiscard]] luisa::compute::Float4x4
    instance_transform(luisa::compute::Expr<luisa::uint> index) const noexcept;
};

}// namespace psycles::luisa_backend::detail
