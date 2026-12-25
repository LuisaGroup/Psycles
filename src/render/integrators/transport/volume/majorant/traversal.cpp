#include <psycles/render/integrators/transport/volume/majorant/traversal.h>

#include <limits>
#include <utility>

#include <luisa/dsl/builtin.h>
#include <luisa/dsl/sugar.h>

namespace psycles::render {

using namespace luisa::compute;

namespace {

inline constexpr std::uint32_t
    float_mantissa_bits = 23u;
inline constexpr float largest_below_two =
    1.9999999f;
inline constexpr float overlap_epsilon =
    5.0e-4f;

// After reflection, moving axes traverse [1, 2] towards smaller coordinates.
// A ray on a split belongs to the cell it is entering. Otherwise the
// t == minimum exit is discarded and the previous cell's bounds can be
// used for an entire segment. Take the predecessor of the *address* only.
// Each dyadic split is exactly representable, so the next float above it
// still selects the upper child. Stationary axes keep their original side.
UInt3 cell_address(Float3 position, Float3 direction) noexcept {
    return as<luisa::uint3>(position) -
           select(make_uint3(0u), make_uint3(1u),
                  direction < make_float3(0.0f));
}

}// namespace

VolumeMajorantTraversal::
    VolumeMajorantTraversal(
        Expr<Buffer<
            VolumeMajorantNodeGpu>> nodes,
        Float ray_maximum) noexcept
    : _nodes{std::move(nodes)},
      _root_node{0u},
      _node{0u},
      _ray_maximum{ray_maximum},
      _support_begin{0.f},
      _support_end{ray_maximum},
      _minimum{ray_maximum},
      _maximum{ray_maximum},
      _ray_origin{make_float3(0.0f)},
      _ray_direction{make_float3(0.0f)},
      _current_position{make_uint3(0u)},
      _scale{float_mantissa_bits},
      _next_scale{float_mantissa_bits},
      _octant_mask{0u},
      _hierarchical{false},
      _valid{false} {}

UInt VolumeMajorantTraversal::_octant()
    const noexcept {
    const auto x =
        (_current_position.x >> _scale) & 1u;
    const auto y =
        ((_current_position.y >> _scale) &
         1u)
        << 1u;
    const auto z =
        ((_current_position.z >> _scale) &
         1u)
        << 2u;
    return (x | y | z) ^ _octant_mask;
}

void VolumeMajorantTraversal::_descend()
    noexcept {
    auto node = _nodes.read(_node);
    $while(node.first_child != -1) {
        _scale -= 1u;
        _node =
            cast<uint>(node.first_child) +
            _octant();
        node = _nodes.read(_node);
    };
}

Float3 VolumeMajorantTraversal::_floor_position()
    const noexcept {
    const auto mask = ~0u << _scale;
    return as<luisa::float3>(
        _current_position &
        make_uint3(mask));
}

Float VolumeMajorantTraversal::_intersect_leaf()
    noexcept {
    const auto box_minimum =
        _floor_position();
    auto intersections =
        (box_minimum - _ray_origin) /
        _ray_direction;
    intersections = select(
        make_float3(
            std::numeric_limits<float>::max()),
        intersections,
        intersections >
            make_float3(_minimum));
    const auto maximum =
        min(
            intersections.x,
            min(
                intersections.y,
                intersections.z));
    const auto next = cell_address(
        select(_ray_direction * maximum + _ray_origin,
               box_minimum,
               intersections == make_float3(maximum)),
        _ray_direction);
    const auto difference =
        (_current_position.x ^ next.x) |
        (_current_position.y ^ next.y) |
        (_current_position.z ^ next.z);
    _current_position = next;
    _next_scale = 32u - clz(difference);
    return min(maximum, _ray_maximum);
}

void VolumeMajorantTraversal::_select_from(
    Bool condition,
    const VolumeMajorantTraversal &source)
    noexcept {
    $if(condition) {
        _root_node = source._root_node;
        _node = source._node;
        _ray_maximum = source._ray_maximum;
        _support_begin = source._support_begin;
        _support_end = source._support_end;
        _minimum = source._minimum;
        _maximum = source._maximum;
        _ray_origin = source._ray_origin;
        _ray_direction = source._ray_direction;
        _current_position =
            source._current_position;
        _scale = source._scale;
        _next_scale = source._next_scale;
        _octant_mask = source._octant_mask;
        _hierarchical =
            source._hierarchical;
        _valid = source._valid;
    };
}

VolumeMajorantTraversal::
    VolumeMajorantTraversal(
        Expr<Buffer<
            VolumeMajorantNodeGpu>> nodes,
        const Var<
            VolumeMajorantRootGpu> &root,
        Float3 ray_origin,
        Float3 ray_direction,
        Float ray_minimum,
        Float ray_maximum) noexcept
    : _nodes{std::move(nodes)},
      _root_node{root.node},
      _node{root.node},
      _ray_maximum{ray_maximum},
      _support_begin{ray_minimum},
      _support_end{ray_maximum},
      _minimum{ray_minimum},
      _maximum{
          std::numeric_limits<float>::max()},
      _ray_origin{make_float3(0.0f)},
      _ray_direction{make_float3(0.0f)},
      _current_position{make_uint3(0u)},
      _scale{float_mantissa_bits},
      _next_scale{float_mantissa_bits},
      _octant_mask{0u},
      _hierarchical{false},
      _valid{false} {
    auto local_position =
        (ray_origin +
         ray_direction * ray_minimum) *
            root.scale +
        root.translation;
    auto local_direction =
        ray_direction * root.scale;
    const auto finite_scale =
        !any(luisa::compute::dsl::isinf(
            root.scale)) &
        !any(luisa::compute::dsl::isnan(
            root.scale));
    const auto positive =
        local_direction >
        make_float3(0.0f);
    _octant_mask =
        select(0u, 1u, positive.x) |
        select(0u, 2u, positive.y) |
        select(0u, 4u, positive.z);
    local_position =
        select(
            local_position,
            make_float3(3.0f) -
                local_position,
            positive);
    local_position =
        min(
            local_position,
            make_float3(
                largest_below_two));
    _ray_direction =
        -abs(local_direction);
    _current_position =
        cell_address(local_position, _ray_direction);
    _ray_origin =
        local_position -
        _ray_direction * ray_minimum;
    _hierarchical =
        finite_scale &
        all(
            local_position >
            make_float3(1.0f));
    _valid =
        ray_minimum < ray_maximum;
    $if(_hierarchical) {
        _descend();
        _maximum = _intersect_leaf();
    }
    $else {
        _maximum = ray_maximum;
    };

    // Infinite-light rays can start just outside a tessellated boundary
    // while retaining the adjacent medium. Only a certified field permits
    // a finite support interval. A homogeneous medium may fill all space.
    $if((root.finite_support != 0u) & finite_scale) {
        const auto origin_scaled = ray_origin * root.scale;
        const auto o = origin_scaled + root.translation;
        const auto d = ray_direction * root.scale;
        const auto stationary = d == make_float3(0.f);
        const auto safe_d = select(d, make_float3(1.f), stationary);
        const auto bound = std::numeric_limits<float>::max();
        const auto pad = (32.f * std::numeric_limits<float>::epsilon()) *
                         luisa::compute::max(make_float3(2.f), abs(origin_scaled) + abs(root.translation));
        const auto lower = make_float3(1.f) - pad;
        const auto upper = make_float3(2.f) + pad;
        const auto a = (lower - o) / safe_d;
        const auto b = (upper - o) / safe_d;
        const auto near_t = select(luisa::compute::min(a, b), make_float3(-bound), stationary);
        const auto far_t = select(luisa::compute::max(a, b), make_float3(bound), stationary);
        _support_begin = luisa::compute::max(ray_minimum, luisa::compute::max(near_t.x, luisa::compute::max(near_t.y, near_t.z)));
        _support_end = luisa::compute::min(ray_maximum, luisa::compute::min(far_t.x, luisa::compute::min(far_t.y, far_t.z)));
        const auto outside = [](Bool fixed, Float v, Float lo, Float hi) {
            return fixed & ((v < lo) | (v > hi));
        };
        const auto misses = outside(stationary.x, o.x, lower.x, upper.x) |
                            outside(stationary.y, o.y, lower.y, upper.y) |
                            outside(stationary.z, o.z, lower.z, upper.z);
        $if(misses | (_support_begin >= _support_end)) {
            _support_begin = ray_minimum;
            _support_end = ray_minimum;
            _maximum = ray_maximum;
            _node = _root_node;
        }
        $elif(ray_minimum < _support_begin) {
            // The leading vacuum participates in overlapping stack reduction.
            _maximum = _support_begin;
            _node = _root_node;
        }
        $else {
            _maximum = luisa::compute::min(_maximum, _support_end);
        };
    };
}

VolumeMajorantLeaf
VolumeMajorantTraversal::current()
    const noexcept {
    const auto node = _nodes.read(_node);
    const auto inside = (_minimum >= _support_begin) & (_minimum < _support_end);
    return {
        .minimum = _minimum,
        .maximum = _maximum,
        .sigma_minimum =
            select(0.f, node.sigma_minimum, inside),
        .sigma_maximum =
            select(0.f, node.sigma_maximum, inside),
        .node = _node,
        .valid =
            _valid &
            (_minimum < _maximum)};
}

Bool VolumeMajorantTraversal::advance()
    noexcept {
    Bool advanced = false;
    $if(_valid &
        (_maximum < _ray_maximum)) {
        $if(_minimum < _support_begin) {
            _minimum = _maximum;
            _maximum = _support_end;
            _node = _root_node;
            _hierarchical = false;
            advanced = true;
        }
        $elif(_maximum >= _support_end) {
            // Preserve the remainder for any other active medium. Truncating
            // the entire ray here would drop another root's contribution.
            _minimum = _maximum;
            _maximum = _ray_maximum;
            _node = _root_node;
            _hierarchical = false;
            advanced = true;
        }
        $elif(_next_scale > float_mantissa_bits) {
            $if((_support_end < _ray_maximum) |
                (abs(_maximum - _ray_maximum) > overlap_epsilon)) {
                _minimum = _maximum;
                _maximum = _support_end;
                _node = _root_node;
                _hierarchical = false;
                advanced = true;
            };
        }
        $else {
            $while(_scale < _next_scale) {
                const auto node =
                    _nodes.read(_node);
                _node =
                    cast<uint>(node.parent);
                _scale += 1u;
            };
            _descend();
            _minimum = _maximum;
            _maximum = luisa::compute::min(_intersect_leaf(), _support_end);
            advanced = true;
        };
    };
    return advanced;
}

}// namespace psycles::render
