#include <psycles/platform/recording.h>
#include <psycles/render/shaders/nodes/voronoi.h>

#include <psycles/render/shaders/nodes/noise.h>

#include <bit>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <type_traits>

#include <luisa/dsl/func.h>
#include <luisa/dsl/sugar.h>

namespace psycles::render::shaders::voronoi {

using namespace luisa::compute;

namespace {

using luisa::compute::Int;
using luisa::compute::Int4;
using luisa::compute::make_int4;

// Device inputs are held as immutable SSA expressions rather than DSL Vars so
// recording never spills them to local allocas inside the neighbor loops.
struct RuntimeConfiguration {
    std::uint32_t dimensions;
    Expr<std::uint32_t> feature;
    Expr<std::uint32_t> metric;
    Expr<bool> normalize;
};

struct FilteredRuntimeConfiguration {
    std::uint32_t dimensions;
    Expr<std::uint32_t> feature;
    Expr<std::uint32_t> metric;
    Expr<bool> normalize;
    RuntimeFilterOptions filter;
};

template<typename ConfigurationType>
struct Parameters {
    ConfigurationType configuration;
    Expr<float> scale;
    Expr<float> detail;
    Expr<float> roughness;
    Expr<float> lacunarity;
    Expr<float> smoothness;
    Expr<float> exponent;
    Expr<float> randomness;
    Expr<float> max_distance;

    [[nodiscard]] Parameters
    with_max_distance(Expr<float> value) const noexcept {
        return Parameters{
            .configuration = configuration,
            .scale = scale,
            .detail = detail,
            .roughness = roughness,
            .lacunarity = lacunarity,
            .smoothness = smoothness,
            .exponent = exponent,
            .randomness = randomness,
            .max_distance = value};
    }
};

struct Octave {
    Float distance{0.0f};
    Float3 color{make_float3(0.0f)};
    Float4 position{make_float4(0.0f)};
};

using VoronoiCallable = luisa::compute::Callable<luisa::float4(
    luisa::float3, float, float, float, float, float, float, float, float)>;

using RuntimeVoronoiCallable =
    luisa::compute::Callable<EvaluationCall(
        luisa::float3, float, float, float, float, float, float, float,
        float, luisa::uint, luisa::uint, bool)>;

[[nodiscard]] std::uint64_t
configuration_key(const Configuration &configuration) noexcept {
    return static_cast<std::uint64_t>(configuration.dimensions) |
           (static_cast<std::uint64_t>(configuration.feature) << 8u) |
           (static_cast<std::uint64_t>(configuration.metric) << 16u) |
           (static_cast<std::uint64_t>(configuration.output) << 24u) |
           (static_cast<std::uint64_t>(configuration.normalize) << 32u);
}

[[nodiscard]] auto &callable_registry() noexcept {
    static std::map<std::uint64_t, std::unique_ptr<VoronoiCallable>> registry;
    return registry;
}

[[nodiscard]] auto &callable_registry_mutex() noexcept {
    static std::mutex mutex;
    return mutex;
}

[[nodiscard]] bool needs_color(const Configuration &configuration) noexcept {
    return configuration.output == compiler::VoronoiOutput::color;
}

[[nodiscard]] bool needs_position(const Configuration &configuration) noexcept {
    return configuration.output == compiler::VoronoiOutput::position ||
           configuration.output == compiler::VoronoiOutput::w;
}

[[nodiscard]] constexpr bool
needs_color(const RuntimeConfiguration &) noexcept {
    return true;
}

[[nodiscard]] constexpr bool
needs_position(const RuntimeConfiguration &) noexcept {
    return true;
}

[[nodiscard]] constexpr bool
needs_color(const FilteredRuntimeConfiguration &configuration) noexcept {
    return configuration.filter.may_need_color;
}

[[nodiscard]] constexpr bool
needs_position(const FilteredRuntimeConfiguration &configuration) noexcept {
    return configuration.filter.may_need_position;
}

template<typename ConfigurationType>
[[nodiscard]] std::uint32_t dimensions(
    const ConfigurationType &configuration) noexcept {
    return configuration.dimensions;
}

[[nodiscard]] bool
is_distance_feature(const Configuration &configuration) noexcept {
    return configuration.feature == compiler::VoronoiFeature::f1 ||
           configuration.feature == compiler::VoronoiFeature::f2 ||
           configuration.feature == compiler::VoronoiFeature::smooth_f1;
}

[[nodiscard]] Float4 input_coordinate(std::uint32_t dimensions,
                                      Expr<float3> vector,
                                      Expr<float> w) noexcept {
    switch (dimensions) {
        case 1u:
            return make_float4(w, 0.0f, 0.0f, 0.0f);
        case 2u:
            return make_float4(vector.x, vector.y, 0.0f, 0.0f);
        case 4u:
            return make_float4(vector, w);
        case 3u:
        default:
            return make_float4(vector, 0.0f);
    }
}

[[nodiscard]] Float4 voronoi_position(std::uint32_t dimensions,
                                      Expr<float4> coordinate) noexcept {
    switch (dimensions) {
        case 1u:
            return make_float4(0.0f, 0.0f, 0.0f, coordinate.x);
        case 2u:
            return make_float4(coordinate.x, coordinate.y, 0.0f, 0.0f);
        case 4u:
            return coordinate;
        case 3u:
        default:
            // Cycles' voronoi_position(float3) uses make_float4(float3),
            // whose defined homogeneous W is 1, including the octave lerp.
            return make_float4(coordinate.xyz(), 1.0f);
    }
}

[[nodiscard]] Float component_sum(Expr<float4> value,
                                  std::uint32_t dimensions) noexcept {
    Float result = value.x;
    if (dimensions >= 2u) {
        result += value.y;
    }
    if (dimensions >= 3u) {
        result += value.z;
    }
    if (dimensions >= 4u) {
        result += value.w;
    }
    return result;
}

[[nodiscard]] Float component_max(Expr<float4> value,
                                  std::uint32_t dimensions) noexcept {
    Float result = value.x;
    if (dimensions >= 2u) {
        result = max(result, value.y);
    }
    if (dimensions >= 3u) {
        result = max(result, value.z);
    }
    if (dimensions >= 4u) {
        result = max(result, value.w);
    }
    return result;
}

[[nodiscard]] Float distance_squared(Expr<float4> a, Expr<float4> b,
                                     std::uint32_t dimensions) noexcept {
    const auto delta = a - b;
    return component_sum(delta * delta, dimensions);
}

enum class VoronoiMetricTag : std::uint32_t {
    single = 0u,
    euclidean =
        static_cast<std::uint32_t>(compiler::VoronoiDistanceMetric::euclidean) + 1u,
    manhattan =
        static_cast<std::uint32_t>(compiler::VoronoiDistanceMetric::manhattan) + 1u,
    chebychev =
        static_cast<std::uint32_t>(compiler::VoronoiDistanceMetric::chebychev) + 1u,
    minkowski =
        static_cast<std::uint32_t>(compiler::VoronoiDistanceMetric::minkowski) + 1u,
};

// Hoists the Minkowski outer-root reciprocal (1 / exponent) once per octave
// so the neighbor loop never recomputes a scalar division per cell.
struct MinkowskiExponent {
    Expr<float> value;
    Expr<float> inverse;

    [[nodiscard]] static MinkowskiExponent
    make(Expr<float> exponent) noexcept {
        return MinkowskiExponent{
            .value = exponent,
            .inverse = 1.0f / exponent};
    }

    [[nodiscard]] Float power(Expr<float> x) const noexcept {
        return pow(x, value);
    }

    [[nodiscard]] Float root(Expr<float> sum) const noexcept {
        return pow(sum, inverse);
    }
};

[[nodiscard]] Float minkowski_power_sum(
    Expr<float4> delta, std::uint32_t dimension_count,
    const MinkowskiExponent &exponent) noexcept {
    Float sum = exponent.power(delta.x);
    if (dimension_count >= 2u) {
        sum += exponent.power(delta.y);
    }
    if (dimension_count >= 3u) {
        sum += exponent.power(delta.z);
    }
    if (dimension_count >= 4u) {
        sum += exponent.power(delta.w);
    }
    return sum;
}

template<VoronoiMetricTag Metric = VoronoiMetricTag::single,
         typename ConfigurationType>
[[nodiscard]] Float voronoi_distance(
    Expr<float4> a, Expr<float4> b,
    const Parameters<ConfigurationType> &parameters,
    const MinkowskiExponent &exponent) noexcept {
    const auto dimension_count = dimensions(parameters.configuration);
    const auto delta = abs(a - b);
    if (dimension_count == 1u) {
        return delta.x;
    }
    const auto euclidean = [&]() noexcept {
        return sqrt(component_sum(delta * delta, dimension_count));
    };
    const auto minkowski = [&]() noexcept {
        return exponent.root(
            minkowski_power_sum(delta, dimension_count, exponent));
    };
    if constexpr (Metric != VoronoiMetricTag::single) {
        if constexpr (Metric == VoronoiMetricTag::euclidean) {
            return euclidean();
        } else if constexpr (Metric == VoronoiMetricTag::manhattan) {
            return component_sum(delta, dimension_count);
        } else if constexpr (Metric == VoronoiMetricTag::chebychev) {
            return component_max(delta, dimension_count);
        } else {
            return minkowski();
        }
    } else if constexpr (std::is_same_v<ConfigurationType, Configuration>) {
        switch (parameters.configuration.metric) {
            case compiler::VoronoiDistanceMetric::euclidean:
                return euclidean();
            case compiler::VoronoiDistanceMetric::manhattan:
                return component_sum(delta, dimension_count);
            case compiler::VoronoiDistanceMetric::chebychev:
                return component_max(delta, dimension_count);
            case compiler::VoronoiDistanceMetric::minkowski:
                return minkowski();
        }
        return 0.0f;
    } else if constexpr (std::is_same_v<ConfigurationType,
                                        FilteredRuntimeConfiguration>) {
        constexpr auto bit_euclidean = 1u << static_cast<std::uint32_t>(
            compiler::VoronoiDistanceMetric::euclidean);
        constexpr auto bit_manhattan = 1u << static_cast<std::uint32_t>(
            compiler::VoronoiDistanceMetric::manhattan);
        constexpr auto bit_chebychev = 1u << static_cast<std::uint32_t>(
            compiler::VoronoiDistanceMetric::chebychev);
        constexpr auto bit_minkowski = 1u << static_cast<std::uint32_t>(
            compiler::VoronoiDistanceMetric::minkowski);
        const auto mask = parameters.configuration.filter.metric_mask & 0xfu;
        if (mask == 0u) {
            return 0.0f;
        }
        if (mask == bit_euclidean) {
            return euclidean();
        }
        if (mask == bit_manhattan) {
            return component_sum(delta, dimension_count);
        }
        if (mask == bit_chebychev) {
            return component_max(delta, dimension_count);
        }
        if (mask == bit_minkowski) {
            return minkowski();
        }
        Float result = 0.0f;
        $switch (parameters.configuration.metric) {
            if ((mask & bit_euclidean) != 0u) {
                $case(static_cast<std::uint32_t>(
                    compiler::VoronoiDistanceMetric::euclidean)) {
                    result = euclidean();
                };
            }
            if ((mask & bit_manhattan) != 0u) {
                $case(static_cast<std::uint32_t>(
                    compiler::VoronoiDistanceMetric::manhattan)) {
                    result = component_sum(delta, dimension_count);
                };
            }
            if ((mask & bit_chebychev) != 0u) {
                $case(static_cast<std::uint32_t>(
                    compiler::VoronoiDistanceMetric::chebychev)) {
                    result = component_max(delta, dimension_count);
                };
            }
            if ((mask & bit_minkowski) != 0u) {
                $case(static_cast<std::uint32_t>(
                    compiler::VoronoiDistanceMetric::minkowski)) {
                    result = minkowski();
                };
            }
            $default {
                luisa::compute::dsl::unreachable(
                    "invalid Cycles Voronoi distance metric");
            };
        };
        return result;
    } else {
        Float result = 0.0f;
        $switch (parameters.configuration.metric) {
            $case(static_cast<std::uint32_t>(
                compiler::VoronoiDistanceMetric::euclidean)) {
                result = euclidean();
            };
            $case(static_cast<std::uint32_t>(
                compiler::VoronoiDistanceMetric::manhattan)) {
                result = component_sum(delta, dimension_count);
            };
            $case(static_cast<std::uint32_t>(
                compiler::VoronoiDistanceMetric::chebychev)) {
                result = component_max(delta, dimension_count);
            };
            $case(static_cast<std::uint32_t>(
                compiler::VoronoiDistanceMetric::minkowski)) {
                result = minkowski();
            };
            $default {
                luisa::compute::dsl::unreachable(
                    "invalid Cycles Voronoi distance metric");
            };
        };
        return result;
    }
}

template<VoronoiMetricTag Metric = VoronoiMetricTag::single,
         typename ConfigurationType>
[[nodiscard]] Float voronoi_distance_bound(
    Expr<float4> a, Expr<float4> b,
    const Parameters<ConfigurationType> &parameters,
    const MinkowskiExponent &exponent) noexcept {
    const auto dimension_count = dimensions(parameters.configuration);
    if (dimension_count == 1u) {
        return abs(a.x - b.x);
    }
    const auto delta = abs(a - b);
    const auto euclidean_bound = [&]() noexcept {
        return component_sum(delta * delta, dimension_count);
    };
    const auto minkowski_bound = [&]() noexcept {
        return minkowski_power_sum(delta, dimension_count, exponent);
    };
    if constexpr (Metric != VoronoiMetricTag::single) {
        if constexpr (Metric == VoronoiMetricTag::euclidean) {
            return euclidean_bound();
        } else if constexpr (Metric == VoronoiMetricTag::minkowski) {
            return minkowski_bound();
        } else {
            return voronoi_distance<Metric>(a, b, parameters, exponent);
        }
    } else if constexpr (std::is_same_v<ConfigurationType, Configuration>) {
        if (parameters.configuration.metric !=
            compiler::VoronoiDistanceMetric::euclidean) {
            if (parameters.configuration.metric ==
                compiler::VoronoiDistanceMetric::minkowski) {
                return minkowski_bound();
            }
            return voronoi_distance(a, b, parameters, exponent);
        }
        return euclidean_bound();
    } else if constexpr (std::is_same_v<ConfigurationType,
                                        FilteredRuntimeConfiguration>) {
        constexpr auto bit_euclidean = 1u << static_cast<std::uint32_t>(
            compiler::VoronoiDistanceMetric::euclidean);
        constexpr auto bit_manhattan = 1u << static_cast<std::uint32_t>(
            compiler::VoronoiDistanceMetric::manhattan);
        constexpr auto bit_chebychev = 1u << static_cast<std::uint32_t>(
            compiler::VoronoiDistanceMetric::chebychev);
        constexpr auto bit_minkowski = 1u << static_cast<std::uint32_t>(
            compiler::VoronoiDistanceMetric::minkowski);
        const auto mask = parameters.configuration.filter.metric_mask & 0xfu;
        if (mask == 0u) {
            return 0.0f;
        }
        if (mask == bit_euclidean) {
            return euclidean_bound();
        }
        if (mask == bit_minkowski) {
            return minkowski_bound();
        }
        if ((mask & (bit_euclidean | bit_minkowski)) == 0u) {
            return voronoi_distance(a, b, parameters, exponent);
        }
        Float result = 0.0f;
        $switch (parameters.configuration.metric) {
            if ((mask & bit_euclidean) != 0u) {
                $case(static_cast<std::uint32_t>(
                    compiler::VoronoiDistanceMetric::euclidean)) {
                    result = euclidean_bound();
                };
            }
            if ((mask & bit_manhattan) != 0u) {
                $case(static_cast<std::uint32_t>(
                    compiler::VoronoiDistanceMetric::manhattan)) {
                    result = component_sum(delta, dimension_count);
                };
            }
            if ((mask & bit_chebychev) != 0u) {
                $case(static_cast<std::uint32_t>(
                    compiler::VoronoiDistanceMetric::chebychev)) {
                    result = component_max(delta, dimension_count);
                };
            }
            if ((mask & bit_minkowski) != 0u) {
                $case(static_cast<std::uint32_t>(
                    compiler::VoronoiDistanceMetric::minkowski)) {
                    result = minkowski_bound();
                };
            }
            $default {
                luisa::compute::dsl::unreachable(
                    "invalid Cycles Voronoi distance metric");
            };
        };
        return result;
    } else {
        Float result = 0.0f;
        $if (parameters.configuration.metric ==
             static_cast<std::uint32_t>(
                 compiler::VoronoiDistanceMetric::euclidean)) {
            result = euclidean_bound();
        }
        $elif (parameters.configuration.metric ==
               static_cast<std::uint32_t>(
                   compiler::VoronoiDistanceMetric::minkowski)) {
            result = minkowski_bound();
        }
        $else {
            result = voronoi_distance(a, b, parameters, exponent);
        };
        return result;
    }
}

void assign_octave(Octave &destination, const Octave &source) noexcept {
    destination.distance = source.distance;
    destination.color = source.color;
    destination.position = source.position;
}

// Filtered DirectJit shaders with multiple reachable metrics resolve the metric
// once per octave rather than inside every neighbor cell. Unfiltered runtime
// evaluation keeps one loop family per feature (Cycles' octave-loop contract).
template<typename ConfigurationType, typename Function>
[[nodiscard]] Octave dispatch_octave_metric(
    const Parameters<ConfigurationType> &parameters,
    Function &&function) noexcept {
    if constexpr (std::is_same_v<ConfigurationType,
                                 FilteredRuntimeConfiguration>) {
        constexpr auto bit_euclidean = 1u << static_cast<std::uint32_t>(
            compiler::VoronoiDistanceMetric::euclidean);
        constexpr auto bit_manhattan = 1u << static_cast<std::uint32_t>(
            compiler::VoronoiDistanceMetric::manhattan);
        constexpr auto bit_chebychev = 1u << static_cast<std::uint32_t>(
            compiler::VoronoiDistanceMetric::chebychev);
        constexpr auto bit_minkowski = 1u << static_cast<std::uint32_t>(
            compiler::VoronoiDistanceMetric::minkowski);
        const auto mask = parameters.configuration.filter.metric_mask & 0xfu;
        if (mask == 0u || std::has_single_bit(mask)) {
            return function.template operator()<VoronoiMetricTag::single>();
        }
        Octave result;
        $switch (parameters.configuration.metric) {
            if ((mask & bit_euclidean) != 0u) {
                $case(static_cast<std::uint32_t>(
                    compiler::VoronoiDistanceMetric::euclidean)) {
                    assign_octave(
                        result, function.template
                                    operator()<VoronoiMetricTag::euclidean>());
                };
            }
            if ((mask & bit_manhattan) != 0u) {
                $case(static_cast<std::uint32_t>(
                    compiler::VoronoiDistanceMetric::manhattan)) {
                    assign_octave(
                        result, function.template
                                    operator()<VoronoiMetricTag::manhattan>());
                };
            }
            if ((mask & bit_chebychev) != 0u) {
                $case(static_cast<std::uint32_t>(
                    compiler::VoronoiDistanceMetric::chebychev)) {
                    assign_octave(
                        result, function.template
                                    operator()<VoronoiMetricTag::chebychev>());
                };
            }
            if ((mask & bit_minkowski) != 0u) {
                $case(static_cast<std::uint32_t>(
                    compiler::VoronoiDistanceMetric::minkowski)) {
                    assign_octave(
                        result, function.template
                                    operator()<VoronoiMetricTag::minkowski>());
                };
            }
            $default {
                luisa::compute::dsl::unreachable(
                    "invalid Cycles Voronoi distance metric");
            };
        };
        return result;
    } else {
        return function.template operator()<VoronoiMetricTag::single>();
    }
}

template<typename Function>
void for_each_offset(std::uint32_t dimensions, int radius,
                     Function &&function) noexcept {
    const auto extent = static_cast<std::uint32_t>(radius * 2 + 1);
    auto offset_component = [radius](UInt index) noexcept {
        return cast<int>(index) - radius;
    };
    if (dimensions == 1u) {
        $for (x, extent) { function(make_int4(offset_component(x), 0, 0, 0)); };
        return;
    }
    if (dimensions == 2u) {
        $for (y, extent) {
            $for (x, extent) {
                function(make_int4(offset_component(x), offset_component(y), 0, 0));
            };
        };
        return;
    }
    if (dimensions == 3u) {
        $for (z, extent) {
            $for (y, extent) {
                $for (x, extent) {
                    function(make_int4(offset_component(x), offset_component(y),
                                       offset_component(z), 0));
                };
            };
        };
        return;
    }
    $for (w, extent) {
        $for (z, extent) {
            $for (y, extent) {
                $for (x, extent) {
                    function(make_int4(offset_component(x), offset_component(y),
                                       offset_component(z), offset_component(w)));
                };
            };
        };
    };
}

[[nodiscard]] Int4 floor_cell(Expr<float4> coordinate) noexcept {
    return make_int4(cast<int>(coordinate.x), cast<int>(coordinate.y),
                     cast<int>(coordinate.z), cast<int>(coordinate.w));
}

[[nodiscard]] Float4 float_cell(Int4 cell) noexcept {
    return make_float4(cast<float>(cell.x), cast<float>(cell.y),
                       cast<float>(cell.z), cast<float>(cell.w));
}

[[nodiscard]] Int4 pcg_hash_3d_from_lcg(Expr<int> vx0, Expr<int> vy0,
                                        Expr<int> vz0,
                                        Expr<int> vyz0) noexcept {
    Int x = vx0 + vyz0;
    Int y = vy0 + vz0 * x;
    Int z = vz0 + x * y;
    x = x ^ (x >> 16);
    y = y ^ (y >> 16);
    z = z ^ (z >> 16);
    x += y * z;
    y += z * x;
    z += x * y;
    return make_int4(x & 0x7fffffff, y & 0x7fffffff, z & 0x7fffffff, 0);
}

[[nodiscard]] Int4 pcg_hash(Expr<int4> cell,
                            std::uint32_t dimensions) noexcept {
    if (dimensions == 2u) {
        Int x = cell.x * 1664525 + 1013904223;
        Int y = cell.y * 1664525 + 1013904223;
        x += y * 1664525;
        y += x * 1664525;
        x = x ^ (x >> 16);
        y = y ^ (y >> 16);
        x += y * 1664525;
        y += x * 1664525;
        return make_int4(x & 0x7fffffff, y & 0x7fffffff, 0, 0);
    }
    if (dimensions == 3u) {
        const Int vx0 = cell.x * 1664525 + 1013904223;
        const Int vy0 = cell.y * 1664525 + 1013904223;
        const Int vz0 = cell.z * 1664525 + 1013904223;
        return pcg_hash_3d_from_lcg(vx0, vy0, vz0, vy0 * vz0);
    }
    Int4 value = cell * 1664525 + 1013904223;
    value.x += value.y * value.w;
    value.y += value.z * value.x;
    value.z += value.x * value.y;
    value.w += value.y * value.z;
    value.x = value.x ^ (value.x >> 16);
    value.y = value.y ^ (value.y >> 16);
    value.z = value.z ^ (value.z >> 16);
    value.w = value.w ^ (value.w >> 16);
    value.x += value.y * value.w;
    value.y += value.z * value.x;
    value.z += value.x * value.y;
    value.w += value.y * value.z;
    value.x &= 0x7fffffff;
    value.y &= 0x7fffffff;
    value.z &= 0x7fffffff;
    value.w &= 0x7fffffff;
    return value;
}

static constexpr float kInverseMaxHash =
    1.0f / static_cast<float>(0x7fffffffu);

[[nodiscard]] Float4 point_hash(Expr<int4> cell,
                                std::uint32_t dimensions) noexcept {
    const auto hash = pcg_hash(cell, dimensions);
    if (dimensions == 2u) {
        return make_float4(cast<float>(hash.x) * kInverseMaxHash,
                           cast<float>(hash.y) * kInverseMaxHash, 0.0f, 0.0f);
    }
    if (dimensions == 3u) {
        return make_float4(cast<float>(hash.x) * kInverseMaxHash,
                           cast<float>(hash.y) * kInverseMaxHash,
                           cast<float>(hash.z) * kInverseMaxHash, 0.0f);
    }
    return make_float4(cast<float>(hash.x), cast<float>(hash.y),
                       cast<float>(hash.z), cast<float>(hash.w)) *
           kInverseMaxHash;
}

[[nodiscard]] Float3 color_hash(Expr<float4> cell_position, Expr<int4> cell,
                                std::uint32_t dimensions) noexcept {
    if (dimensions == 1u) {
        return shaders::noise::hash_float_to_color(cell_position.x);
    }
    const auto hash = dimensions == 2u ? pcg_hash(make_int4(cell.x, cell.y, 0, 0), 3u) : pcg_hash(cell, dimensions);
    return make_float3(cast<float>(hash.x), cast<float>(hash.y),
                       cast<float>(hash.z)) *
           kInverseMaxHash;
}

template<typename ConfigurationType>
[[nodiscard]] Float4 random_point(
    Expr<float4> cell_position, Expr<int4> neighbor_cell,
    Expr<float4> offset_float,
    const Parameters<ConfigurationType> &parameters) noexcept {
    const auto dimension_count = dimensions(parameters.configuration);
    if (dimension_count == 1u) {
        return offset_float + make_float4(shaders::noise::hash_float(
                                  cell_position.x + offset_float.x)) *
                                  parameters.randomness;
    }
    return offset_float +
           point_hash(neighbor_cell, dimension_count) *
               parameters.randomness;
}

template<typename ConfigurationType>
[[nodiscard]] Float4 random_point(
    Expr<float4> cell_position, Expr<int4> cell, Expr<int4> offset,
    const Parameters<ConfigurationType> &parameters) noexcept {
    return random_point(cell_position, cell + offset, float_cell(offset),
                        parameters);
}

template<typename ConfigurationType>
[[nodiscard]] Octave
voronoi_f1(const Parameters<ConfigurationType> &parameters,
           Expr<float4> coordinate) noexcept {
    return dispatch_octave_metric(
        parameters, [&]<VoronoiMetricTag Metric>() noexcept -> Octave {
    const auto dimension_count = dimensions(parameters.configuration);
    const auto cell_position = floor(coordinate);
    const auto local_position = coordinate - cell_position;
    const auto cell = floor_cell(cell_position);
    const auto exponent = MinkowskiExponent::make(parameters.exponent);
    Float minimum_distance = std::numeric_limits<float>::max();
    Int4 target_offset = make_int4(0);
    Float4 target_position = make_float4(0.0f);
    if (dimension_count == 3u) {
        const auto randomness = parameters.randomness;
        $for (z, 3u) {
            const Int oz = cast<int>(z) - 1;
            const Float oz_f = cast<float>(oz);
            const Int vz0 = (cell.z + oz) * 1664525 + 1013904223;
            $for (y, 3u) {
                const Int oy = cast<int>(y) - 1;
                const Float oy_f = cast<float>(oy);
                const Int vy0 = (cell.y + oy) * 1664525 + 1013904223;
                const Int vyz0 = vy0 * vz0;
                $for (x, 3u) {
                    const Int ox = cast<int>(x) - 1;
                    const Float ox_f = cast<float>(ox);
                    const Int vx0 = (cell.x + ox) * 1664525 + 1013904223;
                    const Int4 h_int = pcg_hash_3d_from_lcg(vx0, vy0, vz0, vyz0);
                    const Float3 h_val = make_float3(
                        cast<float>(h_int.x), cast<float>(h_int.y),
                        cast<float>(h_int.z)) * kInverseMaxHash;
                    const Float4 point_position = make_float4(
                        make_float3(ox_f, oy_f, oz_f) + h_val * randomness, 0.0f);
                    Float distance_to_point;
                    if constexpr (Metric == VoronoiMetricTag::euclidean) {
                        const Float3 d = point_position.xyz() - local_position.xyz();
                        distance_to_point = dot(d, d);
                    } else {
                        distance_to_point = voronoi_distance_bound<Metric>(
                            point_position, local_position, parameters, exponent);
                    }
                    const Bool better = distance_to_point < minimum_distance;
                    target_offset = select(target_offset, make_int4(ox, oy, oz, 0), better);
                    target_position = select(target_position, point_position, better);
                    minimum_distance =
                        luisa::compute::min(minimum_distance, distance_to_point);
                };
            };
        };
    } else {
        for_each_offset(dimension_count, 1, [&](Int4 offset) noexcept {
            const auto point_position =
                random_point(cell_position, cell, offset, parameters);
            const auto distance_to_point = voronoi_distance_bound<Metric>(
                point_position, local_position, parameters, exponent);
            const Bool better = distance_to_point < minimum_distance;
            target_offset = select(target_offset, offset, better);
            target_position = select(target_position, point_position, better);
            minimum_distance =
                luisa::compute::min(minimum_distance, distance_to_point);
        });
    }
    Octave octave;
    if constexpr (Metric == VoronoiMetricTag::euclidean) {
        octave.distance = dimension_count == 1u ? minimum_distance : sqrt(minimum_distance);
    } else {
        octave.distance = voronoi_distance<Metric>(
            target_position, local_position, parameters, exponent);
    }
    if (needs_color(parameters.configuration)) {
        octave.color = color_hash(cell_position + float_cell(target_offset),
                                  cell + target_offset, dimension_count);
    }
    if (needs_position(parameters.configuration)) {
        octave.position =
            voronoi_position(dimension_count,
                             target_position + cell_position);
    }
    return octave;
        });
}

template<typename ConfigurationType>
[[nodiscard]] Octave
voronoi_f2(const Parameters<ConfigurationType> &parameters,
           Expr<float4> coordinate) noexcept {
    return dispatch_octave_metric(
        parameters, [&]<VoronoiMetricTag Metric>() noexcept -> Octave {
    const auto dimension_count = dimensions(parameters.configuration);
    const auto cell_position = floor(coordinate);
    const auto local_position = coordinate - cell_position;
    const auto cell = floor_cell(cell_position);
    const auto exponent = MinkowskiExponent::make(parameters.exponent);
    Float distance_f1 = std::numeric_limits<float>::max();
    Float distance_f2 = std::numeric_limits<float>::max();
    Int4 offset_f1 = make_int4(0);
    Int4 offset_f2 = make_int4(0);
    Float4 position_f1 = make_float4(0.0f);
    Float4 position_f2 = make_float4(0.0f);
    for_each_offset(dimension_count, 1, [&](Int4 offset) noexcept {
        const auto point_position =
            random_point(cell_position, cell, offset, parameters);
        const auto distance_to_point = voronoi_distance<Metric>(
            point_position, local_position, parameters, exponent);
        const Bool better_f1 = distance_to_point < distance_f1;
        const Bool better_f2 = distance_to_point < distance_f2;
        // A new F1 shifts the previous F1 into F2; otherwise F2 takes the
        // candidate when it beats the previous F2.
        distance_f2 = select(
            luisa::compute::min(distance_f2, distance_to_point),
            distance_f1, better_f1);
        offset_f2 = select(select(offset_f2, offset, better_f2),
                           offset_f1, better_f1);
        position_f2 = select(select(position_f2, point_position, better_f2),
                             position_f1, better_f1);
        distance_f1 =
            luisa::compute::min(distance_f1, distance_to_point);
        offset_f1 = select(offset_f1, offset, better_f1);
        position_f1 = select(position_f1, point_position, better_f1);
    });
    Octave octave;
    octave.distance = distance_f2;
    if (needs_color(parameters.configuration)) {
        octave.color = color_hash(cell_position + float_cell(offset_f2),
                                  cell + offset_f2, dimension_count);
    }
    if (needs_position(parameters.configuration)) {
        octave.position =
            voronoi_position(dimension_count, position_f2 + cell_position);
    }
    return octave;
        });
}

template<typename ConfigurationType>
[[nodiscard]] Octave
voronoi_smooth_f1(const Parameters<ConfigurationType> &parameters,
                  Expr<float4> coordinate) noexcept {
    return dispatch_octave_metric(
        parameters, [&]<VoronoiMetricTag Metric>() noexcept -> Octave {
    const auto dimension_count = dimensions(parameters.configuration);
    const auto cell_position = floor(coordinate);
    const auto local_position = coordinate - cell_position;
    const auto cell = floor_cell(cell_position);
    const auto exponent = MinkowskiExponent::make(parameters.exponent);
    // Callers guarantee smoothness != 0 and clamp it to [0, 0.5]; hoist both
    // smoothness reciprocals out of the (2r+1)^d neighbor loop.
    const auto half_inv_smooth = 0.5f / parameters.smoothness;
    const auto inv_corr_scale = 1.0f / (1.0f + 3.0f * parameters.smoothness);
    Float smooth_distance = 0.0f;
    Float3 smooth_color = make_float3(0.0f);
    Float4 smooth_position = make_float4(0.0f);
    Bool first = true;
    Float threshold = 0.0f;
    auto blend_smooth = [&](Expr<float> dist, Expr<float3> col,
                            Expr<float4> pos) noexcept {
        $if (first) {
            smooth_distance = dist;
            if (needs_color(parameters.configuration)) { smooth_color = col; }
            if (needs_position(parameters.configuration)) { smooth_position = pos; }
            first = false;
        } $else {
            const auto t = clamp(
                0.5f + (smooth_distance - dist) * half_inv_smooth, 0.0f, 1.0f);
            const auto h = t * t * (3.0f - 2.0f * t);
            const auto corr = parameters.smoothness * h * (1.0f - h);
            smooth_distance = lerp(smooth_distance, dist, h) - corr;
            const auto sc = corr * inv_corr_scale;
            if (needs_color(parameters.configuration)) {
                smooth_color = lerp(smooth_color, col, h) - sc;
            }
            if (needs_position(parameters.configuration)) {
                smooth_position = lerp(smooth_position, pos, h) - sc;
            }
        };
        // Exact smoothstep cutoff: h == 0 whenever dist >= smooth_distance + smoothness.
        threshold = luisa::compute::max(
            smooth_distance + parameters.smoothness, 0.0f) * 1.00001f;
    };
    if (dimension_count == 3u) {
        constexpr auto inv_max = 1.0f / static_cast<float>(0x7fffffffu);
        const auto r = parameters.randomness;
        const Bool can_prune =
            (Metric == VoronoiMetricTag::minkowski ||
             Metric == VoronoiMetricTag::single)
                ? (parameters.exponent > 0.0f)
                : Bool{true};
        Float threshold_sq = 0.0f, threshold_pow = 0.0f;
        auto update3 = [&](Expr<float> dist, Expr<float3> col,
                           Expr<float3> pos) noexcept {
            blend_smooth(dist, col, make_float4(pos, 0.0f));
            if constexpr (Metric == VoronoiMetricTag::euclidean) {
                threshold_sq = threshold * threshold;
            } else if constexpr (Metric == VoronoiMetricTag::minkowski) {
                $if (can_prune) { threshold_pow = exponent.power(threshold); };
            }
        };
        auto axis_min = [&](Expr<float> b) noexcept -> Float {
            return luisa::compute::max(
                luisa::compute::max(Float{b}, Float{-(b + r)}), 0.0f);
        };
        $for (z, 5u) {
            const Int oz = cast<int>(z) - 2;
            const Float oz_f = cast<float>(oz), bz = oz_f - local_position.z;
            const Float dz_min = axis_min(bz);
            $if (first | !can_prune | (dz_min < threshold)) {
                const Int vz0 = (cell.z + oz) * 1664525 + 1013904223;
                const Float dz2 = dz_min * dz_min;
                $for (y, 5u) {
                    const Int oy = cast<int>(y) - 2;
                    const Float oy_f = cast<float>(oy), by = oy_f - local_position.y;
                    const Float dy_min = axis_min(by);
                    Bool y_ok = first | !can_prune | (dy_min < threshold);
                    if constexpr (Metric == VoronoiMetricTag::euclidean) {
                        y_ok = first | ((dz2 + dy_min * dy_min) < threshold_sq);
                    } else if constexpr (Metric == VoronoiMetricTag::manhattan) {
                        y_ok = first | ((dz_min + dy_min) < threshold);
                    }
                    $if (y_ok) {
                        const Int vy0 = (cell.y + oy) * 1664525 + 1013904223;
                        const Int vyz0 = vy0 * vz0;
                        const Float dzy2 = dz2 + dy_min * dy_min;
                        const Float dzy1 = dz_min + dy_min;
                        $for (x, 5u) {
                            const Int ox = cast<int>(x) - 2;
                            const Float ox_f = cast<float>(ox), bx = ox_f - local_position.x;
                            const Float dx_min = axis_min(bx);
                            Bool x_ok = first | !can_prune | (dx_min < threshold);
                            if constexpr (Metric == VoronoiMetricTag::euclidean) {
                                x_ok = first | ((dzy2 + dx_min * dx_min) < threshold_sq);
                            } else if constexpr (Metric == VoronoiMetricTag::manhattan) {
                                x_ok = first | ((dzy1 + dx_min) < threshold);
                            }
                            $if (x_ok) {
                                const Int vx0 = (cell.x + ox) * 1664525 + 1013904223;
                                const Int4 hi = pcg_hash_3d_from_lcg(vx0, vy0, vz0, vyz0);
                                // In 3D, color_hash and point_hash share the exact same PCG hash.
                                const Float3 hv = make_float3(
                                    cast<float>(hi.x), cast<float>(hi.y),
                                    cast<float>(hi.z)) * inv_max;
                                const Float3 ds = make_float3(bx, by, bz) + hv * r;
                                const auto pt = [&]() noexcept {
                                    return make_float3(ox_f, oy_f, oz_f) + hv * r;
                                };
                                if constexpr (Metric == VoronoiMetricTag::euclidean) {
                                    const Float d2 = dot(ds, ds);
                                    $if (first | (d2 < threshold_sq)) { update3(sqrt(d2), hv, pt()); };
                                } else if constexpr (Metric == VoronoiMetricTag::manhattan) {
                                    const Float3 d = abs(ds);
                                    const Float dist = d.x + d.y + d.z;
                                    $if (first | (dist < threshold)) { update3(dist, hv, pt()); };
                                } else if constexpr (Metric == VoronoiMetricTag::chebychev) {
                                    const Float3 d = abs(ds);
                                    const Float dist = luisa::compute::max(
                                        d.x, luisa::compute::max(d.y, d.z));
                                    $if (first | (dist < threshold)) { update3(dist, hv, pt()); };
                                } else if constexpr (Metric == VoronoiMetricTag::minkowski) {
                                    const Float3 d = abs(ds);
                                    const Float dm = luisa::compute::max(
                                        d.x, luisa::compute::max(d.y, d.z));
                                    $if (first | !can_prune | (dm < threshold)) {
                                        const Float ps = exponent.power(d.x) +
                                                         exponent.power(d.y) +
                                                         exponent.power(d.z);
                                        $if (first | !can_prune | (ps < threshold_pow)) {
                                            update3(exponent.root(ps), hv, pt());
                                        };
                                    };
                                } else {
                                    const Float3 p3 = pt();
                                    const Float dist = voronoi_distance<Metric>(
                                        make_float4(p3, 0.0f), local_position,
                                        parameters, exponent);
                                    $if (first | !can_prune | (dist < threshold)) {
                                        update3(dist, hv, p3);
                                    };
                                }
                            };
                        };
                    };
                };
            };
        };
    } else {
        for_each_offset(dimension_count, 2, [&](Int4 offset) noexcept {
            const auto offset_float = float_cell(offset);
            const auto neighbor_cell = cell + offset;
            Float4 point_position;
            Float4 h_val = make_float4(0.0f);
            if (dimension_count == 1u) {
                point_position = offset_float +
                    make_float4(shaders::noise::hash_float(
                        cell_position.x + offset_float.x)) * parameters.randomness;
            } else {
                h_val = point_hash(neighbor_cell, dimension_count);
                point_position = offset_float + h_val * parameters.randomness;
            }
            const auto dist = voronoi_distance<Metric>(
                point_position, local_position, parameters, exponent);
            $if (first | (dist < threshold)) {
                Float3 col = make_float3(0.0f);
                if (needs_color(parameters.configuration)) {
                    col = dimension_count >= 3u
                              ? h_val.xyz()
                              : color_hash(cell_position + offset_float,
                                           neighbor_cell, dimension_count);
                }
                blend_smooth(dist, col, point_position);
            };
        });
    }
    Octave octave;
    octave.distance = smooth_distance;
    if (needs_color(parameters.configuration)) { octave.color = smooth_color; }
    if (needs_position(parameters.configuration)) {
        octave.position =
            voronoi_position(dimension_count, cell_position + smooth_position);
    }
    return octave;
        });
}

template<typename ConfigurationType>
[[nodiscard]] Octave
evaluate_octave(const Parameters<ConfigurationType> &parameters,
                Expr<float4> coordinate) noexcept {
    if constexpr (std::is_same_v<ConfigurationType, Configuration>) {
        switch (parameters.configuration.feature) {
            case compiler::VoronoiFeature::f2:
                return voronoi_f2(parameters, coordinate);
            case compiler::VoronoiFeature::smooth_f1: {
                Octave octave;
                $if (parameters.smoothness != 0.0f) {
                    const auto smooth =
                        voronoi_smooth_f1(parameters, coordinate);
                    assign_octave(octave, smooth);
                }
                $else {
                    const auto f1 = voronoi_f1(parameters, coordinate);
                    assign_octave(octave, f1);
                };
                return octave;
            }
            case compiler::VoronoiFeature::f1:
            default:
                return voronoi_f1(parameters, coordinate);
        }
    } else if constexpr (std::is_same_v<ConfigurationType,
                                        FilteredRuntimeConfiguration>) {
        constexpr auto bit_f1 = 1u << static_cast<std::uint32_t>(
            compiler::VoronoiFeature::f1);
        constexpr auto bit_f2 = 1u << static_cast<std::uint32_t>(
            compiler::VoronoiFeature::f2);
        constexpr auto bit_smooth_f1 = 1u << static_cast<std::uint32_t>(
            compiler::VoronoiFeature::smooth_f1);
        const auto mask =
            parameters.configuration.filter.feature_mask &
            (bit_f1 | bit_f2 | bit_smooth_f1);
        if (mask == 0u) {
            return Octave{};
        }
        if (mask == bit_f1) {
            return voronoi_f1(parameters, coordinate);
        }
        if (mask == bit_f2) {
            return voronoi_f2(parameters, coordinate);
        }
        if (mask == bit_smooth_f1) {
            Octave octave;
            $if (parameters.smoothness != 0.0f) {
                const auto smooth = voronoi_smooth_f1(parameters, coordinate);
                assign_octave(octave, smooth);
            }
            $else {
                const auto f1 = voronoi_f1(parameters, coordinate);
                assign_octave(octave, f1);
            };
            return octave;
        }
        if (mask == (bit_f1 | bit_f2)) {
            Octave result;
            $if (parameters.configuration.feature ==
                 static_cast<std::uint32_t>(compiler::VoronoiFeature::f2)) {
                const auto f2 = voronoi_f2(parameters, coordinate);
                assign_octave(result, f2);
            }
            $else {
                const auto f1 = voronoi_f1(parameters, coordinate);
                assign_octave(result, f1);
            };
            return result;
        }
        if (mask == (bit_f1 | bit_smooth_f1)) {
            Octave result;
            $if ((parameters.configuration.feature ==
                  static_cast<std::uint32_t>(
                      compiler::VoronoiFeature::smooth_f1)) &
                 (parameters.smoothness != 0.0f)) {
                const auto smooth = voronoi_smooth_f1(parameters, coordinate);
                assign_octave(result, smooth);
            }
            $else {
                const auto f1 = voronoi_f1(parameters, coordinate);
                assign_octave(result, f1);
            };
            return result;
        }
        Octave result;
        $if (parameters.configuration.feature == static_cast<std::uint32_t>(
                 compiler::VoronoiFeature::f2)) {
            const auto f2 = voronoi_f2(parameters, coordinate);
            assign_octave(result, f2);
        }
        $elif ((parameters.configuration.feature == static_cast<std::uint32_t>(
                    compiler::VoronoiFeature::smooth_f1)) &
               (parameters.smoothness != 0.0f)) {
            const auto smooth = voronoi_smooth_f1(parameters, coordinate);
            assign_octave(result, smooth);
        }
        $else {
            const auto f1 = voronoi_f1(parameters, coordinate);
            assign_octave(result, f1);
        };
        return result;
    } else {
        Octave result;
        // Cycles' fractal_voronoi_x_fx has one shared F1 fallback for
        // ordinary F1 and zero-smoothness Smooth F1. Keep that same join
        // before recording the complete neighborhood search.
        $if (parameters.configuration.feature == static_cast<std::uint32_t>(
                 compiler::VoronoiFeature::f2)) {
            const auto f2 = voronoi_f2(parameters, coordinate);
            assign_octave(result, f2);
        }
        $elif ((parameters.configuration.feature == static_cast<std::uint32_t>(
                    compiler::VoronoiFeature::smooth_f1)) &
               (parameters.smoothness != 0.0f)) {
            const auto smooth = voronoi_smooth_f1(parameters, coordinate);
            assign_octave(result, smooth);
        }
        $else {
            const auto f1 = voronoi_f1(parameters, coordinate);
            assign_octave(result, f1);
        };
        return result;
    }
}

template<typename ConfigurationType>
[[nodiscard]] Float
distance_to_edge(const Parameters<ConfigurationType> &parameters,
                 Expr<float4> coordinate) noexcept {
    const auto dimension_count = dimensions(parameters.configuration);
    const auto cell_position = floor(coordinate);
    const auto local_position = coordinate - cell_position;
    if (dimension_count == 1u) {
        const auto middle =
            shaders::noise::hash_float(cell_position.x) * parameters.randomness;
        const auto left = -1.0f + shaders::noise::hash_float(cell_position.x - 1.0f) *
                                      parameters.randomness;
        const auto right = 1.0f + shaders::noise::hash_float(cell_position.x + 1.0f) *
                                      parameters.randomness;
        return min(abs((middle + left) * 0.5f - local_position.x),
                   abs((middle + right) * 0.5f - local_position.x));
    }
    const auto cell = floor_cell(cell_position);
    Float4 vector_to_closest = make_float4(0.0f);
    Float minimum_distance = std::numeric_limits<float>::max();
    for_each_offset(dimension_count, 1, [&](Int4 offset) noexcept {
        const auto vector_to_point =
            random_point(cell_position, cell, offset, parameters) - local_position;
        const auto distance_to_point =
            component_sum(vector_to_point * vector_to_point, dimension_count);
        const Bool better = distance_to_point < minimum_distance;
        vector_to_closest = select(vector_to_closest, vector_to_point, better);
        minimum_distance =
            luisa::compute::min(minimum_distance, distance_to_point);
    });
    minimum_distance = std::numeric_limits<float>::max();
    for_each_offset(dimension_count, 1, [&](Int4 offset) noexcept {
        const auto vector_to_point =
            random_point(cell_position, cell, offset, parameters) - local_position;
        const auto perpendicular = vector_to_point - vector_to_closest;
        const auto perpendicular_squared =
            component_sum(perpendicular * perpendicular, dimension_count);
        $if (perpendicular_squared > 0.0001f) {
            // Guarded by perpendicular_squared > 1e-4, so native rsqrt is
            // strictly in-domain and replaces both sqrt and scalar division.
            const auto distance =
                component_sum((vector_to_closest + vector_to_point) * perpendicular,
                              dimension_count) *
                (0.5f * rsqrt(perpendicular_squared));
            minimum_distance =
                luisa::compute::min(minimum_distance, distance);
        };
    });
    return minimum_distance;
}

[[nodiscard]] Bool nonzero_offset(Int4 offset,
                                  std::uint32_t dimensions) noexcept {
    auto result = offset.x != 0;
    if (dimensions >= 2u) {
        result |= offset.y != 0;
    }
    if (dimensions >= 3u) {
        result |= offset.z != 0;
    }
    if (dimensions >= 4u) {
        result |= offset.w != 0;
    }
    return result;
}

template<typename ConfigurationType>
[[nodiscard]] Float
n_sphere_radius(const Parameters<ConfigurationType> &parameters,
                Expr<float4> coordinate) noexcept {
    const auto dimension_count = dimensions(parameters.configuration);
    const auto cell_position = floor(coordinate);
    const auto local_position = coordinate - cell_position;
    const auto cell = floor_cell(cell_position);
    if (dimension_count == 1u) {
        Float closest_point = 0.0f;
        Int closest_offset = 0;
        Float minimum_distance = std::numeric_limits<float>::max();
        for_each_offset(dimension_count, 1, [&](Int4 offset) noexcept {
            const auto point = random_point(cell_position, cell, offset, parameters);
            const auto distance = abs(point.x - local_position.x);
            const Bool better = distance < minimum_distance;
            closest_point = select(closest_point, point.x, better);
            closest_offset = select(closest_offset, offset.x, better);
            minimum_distance = min(minimum_distance, distance);
        });
        minimum_distance = std::numeric_limits<float>::max();
        Float closest_neighbor = 0.0f;
        for_each_offset(dimension_count, 1, [&](Int4 neighbor) noexcept {
            $if (neighbor.x != 0) {
                const auto offset =
                    make_int4(neighbor.x + closest_offset, 0, 0, 0);
                const auto point =
                    random_point(cell_position, cell, offset, parameters);
                const auto distance = abs(closest_point - point.x);
                closest_neighbor = select(closest_neighbor, point.x,
                                          distance < minimum_distance);
                minimum_distance =
                    luisa::compute::min(minimum_distance, distance);
            };
        });
        return abs(closest_neighbor - closest_point) * 0.5f;
    }
    Float4 closest_point = make_float4(0.0f);
    Int4 closest_offset = make_int4(0);
    Float minimum_distance_squared = std::numeric_limits<float>::max();
    for_each_offset(dimension_count, 1, [&](Int4 offset) noexcept {
        const auto point = random_point(cell_position, cell, offset, parameters);
        const auto squared =
            distance_squared(point, local_position, dimension_count);
        const Bool better = squared < minimum_distance_squared;
        closest_point = select(closest_point, point, better);
        closest_offset = select(closest_offset, offset, better);
        minimum_distance_squared =
            luisa::compute::min(minimum_distance_squared, squared);
    });
    minimum_distance_squared = std::numeric_limits<float>::max();
    Float4 closest_neighbor = make_float4(0.0f);
    for_each_offset(dimension_count, 1, [&](Int4 neighbor_offset) noexcept {
        $if (nonzero_offset(neighbor_offset, dimension_count)) {
            const auto offset = neighbor_offset + closest_offset;
            const auto point = random_point(cell_position, cell, offset, parameters);
            const auto squared =
                distance_squared(closest_point, point, dimension_count);
            closest_neighbor = select(closest_neighbor, point,
                                      squared < minimum_distance_squared);
            minimum_distance_squared =
                luisa::compute::min(minimum_distance_squared, squared);
        };
    });
    return sqrt(distance_squared(closest_neighbor, closest_point,
                                 dimension_count)) *
           0.5f;
}

template<typename ConfigurationType>
[[nodiscard]] Octave
fractal_distance_feature(const Parameters<ConfigurationType> &parameters,
                         Expr<float4> coordinate) noexcept {
    if constexpr (std::is_same_v<ConfigurationType,
                                 FilteredRuntimeConfiguration>) {
        if (!parameters.configuration.filter.may_have_detail) {
            auto output = evaluate_octave(parameters, coordinate);
            if (parameters.configuration.filter.may_normalize) {
                $if (parameters.configuration.normalize) {
                    output.distance /= parameters.max_distance;
                };
            }
            if (needs_position(parameters.configuration)) {
                output.position =
                    select(make_float4(0.0f),
                           output.position / parameters.scale,
                           parameters.scale != 0.0f);
            }
            return output;
        }
    }
    Float amplitude = 1.0f;
    Float maximum_amplitude = 0.0f;
    Float frequency = 1.0f;
    Octave output;
    const auto zero_input =
        (parameters.detail == 0.0f) | (parameters.roughness == 0.0f);
    const auto remainder = parameters.detail - floor(parameters.detail);
    const auto iterations = cast<luisa::uint>(ceil(parameters.detail)) + 1u;
    $for (iteration, iterations) {
        const auto octave = evaluate_octave(parameters, coordinate * frequency);
        $if (zero_input) {
            maximum_amplitude = 1.0f;
            assign_octave(output, octave);
            $break;
        };
        $if (cast<float>(iteration) <= parameters.detail) {
            maximum_amplitude += amplitude;
            output.distance += octave.distance * amplitude;
            if (needs_color(parameters.configuration)) {
                output.color += octave.color * amplitude;
            }
            if (needs_position(parameters.configuration)) {
                output.position =
                    lerp(output.position, octave.position / frequency, amplitude);
            }
            frequency *= parameters.lacunarity;
            amplitude *= parameters.roughness;
        }
        $else {
            $if (remainder != 0.0f) {
                maximum_amplitude =
                    lerp(maximum_amplitude, maximum_amplitude + amplitude, remainder);
                output.distance =
                    lerp(output.distance, output.distance + octave.distance * amplitude,
                         remainder);
                if (needs_color(parameters.configuration)) {
                    output.color = lerp(
                        output.color, output.color + octave.color * amplitude, remainder);
                }
                if (needs_position(parameters.configuration)) {
                    output.position = lerp(
                        output.position,
                        lerp(output.position, octave.position / frequency, amplitude),
                        remainder);
                }
            };
        };
    };
    const auto normalize = [&]() noexcept {
        output.distance /= maximum_amplitude * parameters.max_distance;
        if (needs_color(parameters.configuration)) {
            output.color /= maximum_amplitude;
        }
    };
    if constexpr (std::is_same_v<ConfigurationType, Configuration>) {
        if (parameters.configuration.normalize) {
            normalize();
        }
    } else if constexpr (std::is_same_v<ConfigurationType,
                                        FilteredRuntimeConfiguration>) {
        if (parameters.configuration.filter.may_normalize) {
            $if (parameters.configuration.normalize) { normalize(); };
        }
    } else {
        $if (parameters.configuration.normalize) { normalize(); };
    }
    if (needs_position(parameters.configuration)) {
        output.position =
            select(make_float4(0.0f), output.position / parameters.scale,
                   parameters.scale != 0.0f);
    }
    return output;
}

template<typename ConfigurationType>
[[nodiscard]] Float
fractal_distance_to_edge(const Parameters<ConfigurationType> &parameters,
                         Expr<float4> coordinate) noexcept {
    if constexpr (std::is_same_v<ConfigurationType,
                                 FilteredRuntimeConfiguration>) {
        if (!parameters.configuration.filter.may_have_detail) {
            auto distance = distance_to_edge(parameters, coordinate);
            if (parameters.configuration.filter.may_normalize) {
                $if (parameters.configuration.normalize) {
                    distance /= parameters.max_distance;
                };
            }
            return distance;
        }
    }
    Float amplitude = 1.0f;
    Float maximum_amplitude = parameters.max_distance;
    Float frequency = 1.0f;
    Float distance = 8.0f;
    const auto zero_input =
        (parameters.detail == 0.0f) | (parameters.roughness == 0.0f);
    const auto iterations = cast<luisa::uint>(ceil(parameters.detail)) + 1u;
    $for (iteration, iterations) {
        const auto octave_distance =
            distance_to_edge(parameters, coordinate * frequency);
        $if (zero_input) {
            distance = octave_distance;
            $break;
        };
        $if (cast<float>(iteration) <= parameters.detail) {
            maximum_amplitude = lerp(maximum_amplitude,
                                     parameters.max_distance / frequency, amplitude);
            distance =
                lerp(distance, min(distance, octave_distance / frequency), amplitude);
            frequency *= parameters.lacunarity;
            amplitude *= parameters.roughness;
        }
        $else {
            const auto remainder = parameters.detail - floor(parameters.detail);
            $if (remainder != 0.0f) {
                const auto lerp_amplitude = lerp(
                    maximum_amplitude, parameters.max_distance / frequency, amplitude);
                maximum_amplitude = lerp(maximum_amplitude, lerp_amplitude, remainder);
                const auto lerp_distance = lerp(
                    distance, min(distance, octave_distance / frequency), amplitude);
                distance = lerp(distance, min(distance, lerp_distance), remainder);
            };
        };
    };
    if constexpr (std::is_same_v<ConfigurationType, Configuration>) {
        if (parameters.configuration.normalize) {
            distance /= maximum_amplitude;
        }
    } else if constexpr (std::is_same_v<ConfigurationType,
                                        FilteredRuntimeConfiguration>) {
        if (parameters.configuration.filter.may_normalize) {
            $if (parameters.configuration.normalize) {
                distance /= maximum_amplitude;
            };
        }
    } else {
        $if (parameters.configuration.normalize) {
            distance /= maximum_amplitude;
        };
    }
    return distance;
}

template<typename ConfigurationType>
[[nodiscard]] Float maximum_distance(
    const Parameters<ConfigurationType> &parameters) noexcept {
    Float result = 0.5f + 0.5f * parameters.randomness;
    if (dimensions(parameters.configuration) > 1u) {
        const auto extent = make_float4(result);
        const auto exponent = MinkowskiExponent::make(parameters.exponent);
        result = voronoi_distance(
            make_float4(0.0f), extent, parameters, exponent);
    }
    if constexpr (std::is_same_v<ConfigurationType, Configuration>) {
        if (parameters.configuration.feature == compiler::VoronoiFeature::f2) {
            result *= 2.0f;
        }
    } else if constexpr (std::is_same_v<ConfigurationType,
                                        FilteredRuntimeConfiguration>) {
        constexpr auto bit_f2 = 1u << static_cast<std::uint32_t>(
            compiler::VoronoiFeature::f2);
        const auto f_mask = parameters.configuration.filter.feature_mask & 0x7u;
        if (f_mask == bit_f2) {
            result *= 2.0f;
        } else if ((f_mask & bit_f2) != 0u) {
            result *= select(
                1.0f, 2.0f,
                parameters.configuration.feature ==
                    static_cast<std::uint32_t>(compiler::VoronoiFeature::f2));
        }
    } else {
        result *= select(
            1.0f, 2.0f,
            parameters.configuration.feature ==
                static_cast<std::uint32_t>(compiler::VoronoiFeature::f2));
    }
    return result;
}

[[nodiscard]] Float4 evaluate_specialized(const Configuration &configuration,
                                          Float3 vector, Float w, Float scale,
                                          Float detail, Float roughness,
                                          Float lacunarity, Float smoothness,
                                          Float exponent,
                                          Float randomness) noexcept {
    Parameters<Configuration> parameters{
        .configuration = configuration,
        .scale = scale,
        .detail = clamp(detail, 0.0f, 15.0f),
        .roughness = clamp(roughness, 0.0f, 1.0f),
        .lacunarity = lacunarity,
        .smoothness = clamp(smoothness * 0.5f, 0.0f, 0.5f),
        .exponent = exponent,
        .randomness = clamp(randomness, 0.0f, 1.0f),
        .max_distance = 0.0f};
    const auto coordinate =
        input_coordinate(configuration.dimensions, vector, w) * scale;
    if (configuration.feature == compiler::VoronoiFeature::distance_to_edge) {
        if (configuration.output != compiler::VoronoiOutput::distance) {
            return make_float4(0.0f);
        }
        return make_float4(fractal_distance_to_edge(
            parameters.with_max_distance(0.5f + 0.5f * parameters.randomness),
            coordinate));
    }
    if (configuration.feature == compiler::VoronoiFeature::n_sphere_radius) {
        if (configuration.output != compiler::VoronoiOutput::radius) {
            return make_float4(0.0f);
        }
        return make_float4(n_sphere_radius(parameters, coordinate));
    }
    if (!is_distance_feature(configuration) ||
        configuration.output == compiler::VoronoiOutput::radius) {
        return make_float4(0.0f);
    }
    const auto output = fractal_distance_feature(
        parameters.with_max_distance(maximum_distance(parameters)), coordinate);
    switch (configuration.output) {
        case compiler::VoronoiOutput::distance:
            return make_float4(output.distance);
        case compiler::VoronoiOutput::color:
            return make_float4(output.color, 1.0f);
        case compiler::VoronoiOutput::position:
            return output.position;
        case compiler::VoronoiOutput::w:
            return make_float4(output.position.w);
        case compiler::VoronoiOutput::radius:
            return make_float4(0.0f);
    }
    return make_float4(0.0f);
}

template<std::uint32_t DimensionCount, bool VoronoiExtraEnabled>
[[nodiscard]] luisa::compute::Var<EvaluationCall>
evaluate_runtime_dimension(
    Float3 vector, Float w, Float scale, Float detail, Float roughness,
    Float lacunarity, Float smoothness, Float exponent, Float randomness,
    UInt feature, UInt metric, Bool normalize) noexcept {
    static_assert(DimensionCount >= 1u && DimensionCount <= 4u);
    Parameters<RuntimeConfiguration> parameters{
        .configuration = RuntimeConfiguration{
            .dimensions = DimensionCount,
            .feature = feature,
            .metric = metric,
            .normalize = normalize},
        .scale = scale,
        .detail = clamp(detail, 0.0f, 15.0f),
        .roughness = clamp(roughness, 0.0f, 1.0f),
        .lacunarity = lacunarity,
        .smoothness = clamp(smoothness * 0.5f, 0.0f, 0.5f),
        .exponent = exponent,
        .randomness = clamp(randomness, 0.0f, 1.0f),
        .max_distance = 0.0f};
    const auto coordinate =
        input_coordinate(DimensionCount, vector, w) * scale;

    luisa::compute::Var<EvaluationCall> result;
    result.color_distance = make_float4(0.0f);
    result.position = make_float4(0.0f);
    result.radius = 0.0f;
    $switch (feature) {
        $case(static_cast<std::uint32_t>(
            compiler::VoronoiFeature::distance_to_edge)) {
            result.color_distance.w = fractal_distance_to_edge(
                parameters.with_max_distance(0.5f + 0.5f * parameters.randomness),
                coordinate);
        };
        $case(static_cast<std::uint32_t>(
            compiler::VoronoiFeature::n_sphere_radius)) {
            result.radius = n_sphere_radius(parameters, coordinate);
        };
        $default {
            // Cycles' IF_KERNEL_NODES_FEATURE(VORONOI_EXTRA) guards only
            // multidimensional X-FX. 1D X-FX and every Edge/Radius path are
            // present in the base node mask. Valid SVM programs guarantee
            // that multidimensional Smooth F1/4D nodes request the bit.
            if constexpr (DimensionCount == 1u || VoronoiExtraEnabled) {
                const auto output = fractal_distance_feature(
                    parameters.with_max_distance(maximum_distance(parameters)),
                    coordinate);
                result.color_distance =
                    make_float4(output.color, output.distance);
                result.position = output.position;
            }
        };
    };
    return result;
}

template<std::uint32_t DimensionCount, bool VoronoiExtraEnabled>
[[nodiscard]] luisa::compute::Var<EvaluationCall>
evaluate_runtime_dimension_filtered(
    RuntimeFilterOptions filter,
    Float3 vector, Float w, Float scale, Float detail, Float roughness,
    Float lacunarity, Float smoothness, Float exponent, Float randomness,
    UInt feature, UInt metric, Bool normalize) noexcept {
    static_assert(DimensionCount >= 1u && DimensionCount <= 4u);
    Parameters<FilteredRuntimeConfiguration> parameters{
        .configuration = FilteredRuntimeConfiguration{
            .dimensions = DimensionCount,
            .feature = feature,
            .metric = metric,
            .normalize = normalize,
            .filter = filter},
        .scale = scale,
        .detail = filter.may_have_detail ? clamp(detail, 0.0f, 15.0f) : Float{0.0f},
        .roughness = filter.may_have_detail ? clamp(roughness, 0.0f, 1.0f) : Float{0.0f},
        .lacunarity = lacunarity,
        .smoothness = (filter.feature_mask &
                       (1u << static_cast<std::uint32_t>(
                            compiler::VoronoiFeature::smooth_f1))) != 0u
                          ? clamp(smoothness * 0.5f, 0.0f, 0.5f)
                          : Float{0.0f},
        .exponent = exponent,
        .randomness = clamp(randomness, 0.0f, 1.0f),
        .max_distance = 0.0f};
    const auto coordinate =
        input_coordinate(DimensionCount, vector, w) * scale;

    luisa::compute::Var<EvaluationCall> result;
    result.color_distance = make_float4(0.0f);
    result.position = make_float4(0.0f);
    result.radius = 0.0f;

    constexpr auto bit_edge = 1u << static_cast<std::uint32_t>(
        compiler::VoronoiFeature::distance_to_edge);
    constexpr auto bit_radius = 1u << static_cast<std::uint32_t>(
        compiler::VoronoiFeature::n_sphere_radius);
    constexpr auto mask_dist_features =
        (1u << static_cast<std::uint32_t>(compiler::VoronoiFeature::f1)) |
        (1u << static_cast<std::uint32_t>(compiler::VoronoiFeature::f2)) |
        (1u << static_cast<std::uint32_t>(compiler::VoronoiFeature::smooth_f1));

    const bool has_edge = (filter.feature_mask & bit_edge) != 0u;
    const bool has_radius =
        (filter.feature_mask & bit_radius) != 0u && filter.may_need_radius;
    const bool has_dist =
        (filter.feature_mask & mask_dist_features) != 0u &&
        (DimensionCount == 1u || VoronoiExtraEnabled);

    const auto emit_edge = [&]() noexcept {
        const auto edge_parameters =
            filter.may_normalize
                ? parameters.with_max_distance(0.5f + 0.5f * parameters.randomness)
                : parameters;
        result.color_distance.w =
            fractal_distance_to_edge(edge_parameters, coordinate);
    };
    const auto emit_radius = [&]() noexcept {
        result.radius = n_sphere_radius(parameters, coordinate);
    };
    const auto emit_dist = [&]() noexcept {
        const auto dist_parameters =
            filter.may_normalize
                ? parameters.with_max_distance(maximum_distance(parameters))
                : parameters;
        const auto output = fractal_distance_feature(dist_parameters, coordinate);
        result.color_distance =
            make_float4(output.color, output.distance);
        if (filter.may_need_position) {
            result.position = output.position;
        }
    };

    const unsigned active_groups =
        (has_edge ? 1u : 0u) + (has_radius ? 1u : 0u) + (has_dist ? 1u : 0u);
    if (active_groups == 0u) {
        return result;
    }
    if (active_groups == 1u &&
        (filter.feature_mask & bit_radius) == 0u) {
        if (has_edge) {
            emit_edge();
        } else {
            emit_dist();
        }
        return result;
    }
    if (active_groups == 1u && has_radius && !has_edge &&
        (filter.feature_mask & mask_dist_features) == 0u) {
        emit_radius();
        return result;
    }

    $switch (feature) {
        if (has_edge) {
            $case(static_cast<std::uint32_t>(
                compiler::VoronoiFeature::distance_to_edge)) {
                emit_edge();
            };
        }
        if ((filter.feature_mask & bit_radius) != 0u) {
            $case(static_cast<std::uint32_t>(
                compiler::VoronoiFeature::n_sphere_radius)) {
                if (has_radius) {
                    emit_radius();
                }
            };
        }
        $default {
            if (has_dist) {
                emit_dist();
            }
        };
    };
    return result;
}

template<std::uint32_t DimensionCount, bool VoronoiExtraEnabled>
[[nodiscard]] RuntimeVoronoiCallable
runtime_callable() noexcept {
    return platform::record_once([] {
        return RuntimeVoronoiCallable{
            [](Float3 vector, Float w, Float scale, Float detail, Float roughness,
               Float lacunarity, Float smoothness, Float exponent,
               Float randomness, UInt feature, UInt metric,
               Bool normalize) noexcept {
                return evaluate_runtime_dimension<DimensionCount,
                                                  VoronoiExtraEnabled>(
                    vector, w, scale, detail, roughness, lacunarity, smoothness,
                    exponent, randomness, feature, metric, normalize);
            }};
    });
}

[[nodiscard]] std::uint64_t
filtered_runtime_key(std::uint32_t dimension_count,
                     bool voronoi_extra_enabled,
                     const RuntimeFilterOptions &filter) noexcept {
    return static_cast<std::uint64_t>(dimension_count & 0x7u) |
           (static_cast<std::uint64_t>(voronoi_extra_enabled ? 1u : 0u) << 3u) |
           (static_cast<std::uint64_t>(filter.feature_mask & 0xffu) << 8u) |
           (static_cast<std::uint64_t>(filter.metric_mask & 0xffu) << 16u) |
           (static_cast<std::uint64_t>(filter.may_have_detail ? 1u : 0u) << 24u) |
           (static_cast<std::uint64_t>(filter.may_normalize ? 1u : 0u) << 25u) |
           (static_cast<std::uint64_t>(filter.may_need_color ? 1u : 0u) << 26u) |
           (static_cast<std::uint64_t>(filter.may_need_position ? 1u : 0u) << 27u) |
           (static_cast<std::uint64_t>(filter.may_need_radius ? 1u : 0u) << 28u);
}

template<std::uint32_t DimensionCount, bool VoronoiExtraEnabled>
[[nodiscard]] const RuntimeVoronoiCallable &
runtime_filtered_callable(RuntimeFilterOptions filter) noexcept {
    struct Registry {
        std::mutex mutex;
        std::map<std::uint64_t, std::unique_ptr<RuntimeVoronoiCallable>> entries;
    };
    static auto &registry = *new Registry{};
    const auto key =
        filtered_runtime_key(DimensionCount, VoronoiExtraEnabled, filter);
    std::scoped_lock lock{registry.mutex};
    auto [it, inserted] = registry.entries.try_emplace(key, nullptr);
    if (inserted || !it->second) {
        auto fn = std::make_unique<RuntimeVoronoiCallable>(
            [filter](Float3 vector, Float w, Float scale, Float detail,
                     Float roughness, Float lacunarity, Float smoothness,
                     Float exponent, Float randomness, UInt feature,
                     UInt metric, Bool normalize) noexcept {
                return evaluate_runtime_dimension_filtered<
                    DimensionCount, VoronoiExtraEnabled>(
                    filter, vector, w, scale, detail, roughness, lacunarity,
                    smoothness, exponent, randomness, feature, metric,
                    normalize);
            });
        char name_buf[64];
        std::snprintf(name_buf, sizeof(name_buf), "cycles_voronoi_d%u_k%08llx",
                      DimensionCount, static_cast<unsigned long long>(key));
        fn->set_name(name_buf);
        it->second = std::move(fn);
    }
    return *it->second;
}

[[nodiscard]] std::unique_ptr<VoronoiCallable>
make_callable(Configuration configuration) noexcept {
    return std::make_unique<VoronoiCallable>(
        [configuration](Float3 vector, Float w, Float scale, Float detail,
                        Float roughness, Float lacunarity, Float smoothness,
                        Float exponent, Float randomness) noexcept {
            return evaluate_specialized(configuration, vector, w, scale, detail,
                                        roughness, lacunarity, smoothness, exponent,
                                        randomness);
        });
}

}// namespace

void prepare(const Configuration &configuration) noexcept {
    const auto key = configuration_key(configuration);
    std::scoped_lock lock{callable_registry_mutex()};
    auto &registry = callable_registry();
    if (!registry.contains(key)) {
        registry.emplace(key, make_callable(configuration));
    }
}

Float4 evaluate(const Configuration &configuration, Float3 vector, Float w,
                Float scale, Float detail, Float roughness, Float lacunarity,
                Float smoothness, Float exponent, Float randomness) noexcept {
    const VoronoiCallable *callable = nullptr;
    {
        std::scoped_lock lock{callable_registry_mutex()};
        const auto iterator =
            callable_registry().find(configuration_key(configuration));
        if (iterator != callable_registry().end()) {
            callable = iterator->second.get();
        }
    }
    if (callable == nullptr) {
        std::abort();
    }
    return (*callable)(vector, w, scale, detail, roughness, lacunarity,
                       smoothness, exponent, randomness);
}

luisa::compute::Var<EvaluationCall> evaluate_runtime(
    bool voronoi_extra_enabled,
    luisa::compute::Expr<std::uint32_t> dimensions_expression,
    luisa::compute::Expr<std::uint32_t> feature_expression,
    luisa::compute::Expr<std::uint32_t> metric_expression,
    luisa::compute::Expr<bool> normalize_expression,
    Float3 vector, Float w, Float scale, Float detail, Float roughness,
    Float lacunarity, Float smoothness, Float exponent,
    Float randomness) noexcept {
    const UInt dimension_count{dimensions_expression};
    const UInt feature{feature_expression};
    const UInt metric{metric_expression};
    const Bool normalize{normalize_expression};
    luisa::compute::Var<EvaluationCall> result;
    const auto evaluate_dimension = [&]<std::uint32_t DimensionCount>() noexcept {
        if (voronoi_extra_enabled) {
            return runtime_callable<DimensionCount, true>()(
                vector, w, scale, detail, roughness, lacunarity, smoothness,
                exponent, randomness, feature, metric, normalize);
        }
        return runtime_callable<DimensionCount, false>()(
            vector, w, scale, detail, roughness, lacunarity, smoothness,
            exponent, randomness, feature, metric, normalize);
    };
    $switch (dimension_count) {
        $case(1u) {
            result = evaluate_dimension.template operator()<1u>();
        };
        $case(2u) {
            result = evaluate_dimension.template operator()<2u>();
        };
        $case(3u) {
            result = evaluate_dimension.template operator()<3u>();
        };
        $case(4u) {
            result = evaluate_dimension.template operator()<4u>();
        };
        $default {
            luisa::compute::dsl::unreachable(
                "invalid Cycles Voronoi dimensions");
        };
    };
    return result;
}

luisa::compute::Var<EvaluationCall> evaluate_runtime_filtered(
    bool voronoi_extra_enabled,
    RuntimeFilterOptions filter_options,
    luisa::compute::Expr<std::uint32_t> dimensions_expression,
    luisa::compute::Expr<std::uint32_t> feature_expression,
    luisa::compute::Expr<std::uint32_t> metric_expression,
    luisa::compute::Expr<bool> normalize_expression,
    Float3 vector, Float w, Float scale, Float detail, Float roughness,
    Float lacunarity, Float smoothness, Float exponent,
    Float randomness) noexcept {
    if (filter_options.is_unfiltered()) {
        return evaluate_runtime(
            voronoi_extra_enabled, dimensions_expression, feature_expression,
            metric_expression, normalize_expression, vector, w, scale, detail,
            roughness, lacunarity, smoothness, exponent, randomness);
    }
    const auto d_mask = filter_options.dimension_mask & 0b11110u;
    if (d_mask == 0u) {
        luisa::compute::Var<EvaluationCall> zero;
        zero.color_distance = make_float4(0.0f);
        zero.position = make_float4(0.0f);
        zero.radius = 0.0f;
        return zero;
    }
    const UInt dimension_count{dimensions_expression};
    const UInt feature{feature_expression};
    const UInt metric{metric_expression};
    const Bool normalize{normalize_expression};
    const auto evaluate_dim = [&]<std::uint32_t D>() noexcept {
        if (voronoi_extra_enabled) {
            return runtime_filtered_callable<D, true>(filter_options)(
                vector, w, scale, detail, roughness, lacunarity, smoothness,
                exponent, randomness, feature, metric, normalize);
        }
        return runtime_filtered_callable<D, false>(filter_options)(
            vector, w, scale, detail, roughness, lacunarity, smoothness,
            exponent, randomness, feature, metric, normalize);
    };
    if (std::has_single_bit(d_mask)) {
        switch (std::countr_zero(d_mask)) {
            case 1u:
                return evaluate_dim.template operator()<1u>();
            case 2u:
                return evaluate_dim.template operator()<2u>();
            case 3u:
                return evaluate_dim.template operator()<3u>();
            case 4u:
                return evaluate_dim.template operator()<4u>();
            default:
                break;
        }
    }
    luisa::compute::Var<EvaluationCall> result;
    result.color_distance = make_float4(0.0f);
    result.position = make_float4(0.0f);
    result.radius = 0.0f;
    $switch (dimension_count) {
        if ((d_mask & (1u << 1u)) != 0u) {
            $case(1u) {
                result = evaluate_dim.template operator()<1u>();
            };
        }
        if ((d_mask & (1u << 2u)) != 0u) {
            $case(2u) {
                result = evaluate_dim.template operator()<2u>();
            };
        }
        if ((d_mask & (1u << 3u)) != 0u) {
            $case(3u) {
                result = evaluate_dim.template operator()<3u>();
            };
        }
        if ((d_mask & (1u << 4u)) != 0u) {
            $case(4u) {
                result = evaluate_dim.template operator()<4u>();
            };
        }
        $default {
            luisa::compute::dsl::unreachable(
                "invalid Cycles Voronoi dimensions");
        };
    };
    return result;
}

}// namespace psycles::render::shaders::voronoi
