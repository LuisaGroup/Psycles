#include "../src/render/schedule/builder.h"
#include "../src/render/integrators/transport/direct/task.h"

#include "../src/render/integrators/transport/surface/tasks.h"
#include "../src/render/schedule/coro/scheduler_factory.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <string_view>
#include <vector>

#include <luisa/luisa-compute.h>

namespace {

using namespace luisa::compute;
using psycles::render::detail::can_split_surface_tasks;
using psycles::render::detail::stage_emitter_evaluation;
using psycles::render::detail::DirectLightSampleState;
using psycles::render::detail::DirectLightingStagePlan;
using psycles::render::detail::finalize_direct_light_sample;
using psycles::render::detail::LightSampleRouletteCallable;
using psycles::render::detail::make_direct_lighting_stage_plan;
using psycles::render::detail::make_path_kernel_scene_stage_plan;
using psycles::render::detail::SceneTraversalStagePlan;

struct PlanCase {
    bool enabled{};
    bool environment{};
    std::uint32_t emissive_meshes{};
    std::uint32_t analytic_lights{};
    std::size_t triangle_geometries{};
    std::size_t curve_geometries{};
};

inline constexpr auto environment_bit = std::uint32_t{1u} << 0u;
inline constexpr auto emissive_mesh_bit = std::uint32_t{1u} << 1u;
inline constexpr auto analytic_nee_bit = std::uint32_t{1u} << 2u;
inline constexpr auto analytic_endpoint_bit = std::uint32_t{1u} << 3u;
inline constexpr auto triangle_primitive_bit = std::uint32_t{1u} << 4u;
inline constexpr auto curve_primitive_bit = std::uint32_t{1u} << 5u;
inline constexpr auto direct_transport_bit = std::uint32_t{1u} << 7u;
inline constexpr auto direct_lighting_bits =
    environment_bit | emissive_mesh_bit | analytic_nee_bit;

[[nodiscard]] constexpr std::uint32_t
plan_mask(DirectLightingStagePlan plan) noexcept {
    return (plan.environment ? environment_bit : 0u) |
           (plan.emissive_mesh ? emissive_mesh_bit : 0u) |
           (plan.analytic ? analytic_nee_bit : 0u) |
         (plan.transport_stage_count() != 0u ? direct_transport_bit : 0u);
}

[[nodiscard]] constexpr std::uint32_t
scene_stage_mask(const PlanCase &test) noexcept {
    const auto plan = make_path_kernel_scene_stage_plan(
      test.enabled, test.environment, test.emissive_meshes,
      test.analytic_lights, test.triangle_geometries,
      test.curve_geometries);
    const auto traversal = plan.traversal;
    return plan_mask(plan.direct_lighting) |
         (plan.analytic_light_endpoints ? analytic_endpoint_bit : 0u) |
         (traversal.primitives.triangles ? triangle_primitive_bit : 0u) |
         (traversal.primitives.curves ? curve_primitive_bit : 0u);
}

constexpr auto cases = std::array{
    PlanCase{},
               PlanCase{.enabled = false,
                        .environment = true,
                        .emissive_meshes = 3u,
                        .analytic_lights = 4u},
               PlanCase{.enabled = true},
               PlanCase{.enabled = true, .environment = true},
               PlanCase{.enabled = true, .emissive_meshes = 1u},
               PlanCase{.enabled = true, .analytic_lights = 1u},
               PlanCase{.enabled = true,
                        .environment = true,
                        .emissive_meshes = 7u,
                        .analytic_lights = 0u},
               PlanCase{.enabled = true,
                        .environment = true,
                        .emissive_meshes = 7u,
                        .analytic_lights = 9u},
               PlanCase{.triangle_geometries = 1u},
               PlanCase{.curve_geometries = 1u},
    PlanCase{.triangle_geometries = 5u, .curve_geometries = 8u}};

[[nodiscard]] constexpr std::uint32_t
expected_mask(const PlanCase &test) noexcept {
    const auto direct =
      test.enabled ? (test.environment ? environment_bit : 0u) |
                         (test.emissive_meshes != 0u ? emissive_mesh_bit : 0u) |
                         (test.analytic_lights != 0u ? analytic_nee_bit : 0u)
            : 0u;
  return direct | (direct != 0u ? direct_transport_bit : 0u) |
         (test.analytic_lights != 0u ? analytic_endpoint_bit : 0u) |
         (test.triangle_geometries != 0u ? triangle_primitive_bit : 0u) |
         (test.curve_geometries != 0u ? curve_primitive_bit : 0u);
}

static_assert(!stage_emitter_evaluation(true, false, false));
static_assert(stage_emitter_evaluation(true, false, true));
static_assert(!stage_emitter_evaluation(true, true, true));
static_assert(!stage_emitter_evaluation(false, false, true));

static_assert(
    plan_mask(make_direct_lighting_stage_plan(true, true, 7u, 0u)) ==
        (environment_bit | emissive_mesh_bit | direct_transport_bit),
    "an absent analytic-light population must not reach the path kernel");
static_assert(make_direct_lighting_stage_plan(false, true, 7u, 9u).size() == 0u,
              "disabled NEE must record no direct-light component");
static_assert(
    make_direct_lighting_stage_plan(true, true, 7u, 9u)
            .transport_stage_count() == 1u,
    "all reachable emitter kinds must share one transport continuation");
static_assert(
    make_direct_lighting_stage_plan(false, true, 7u, 9u)
            .transport_stage_count() == 0u,
    "an empty proposal plan must not record a transport continuation");
static_assert(make_path_kernel_scene_stage_plan(false, false, 0u, 1u, 0u, 0u)
        .analytic_light_endpoints,
    "forward analytic-light endpoints do not depend on NEE");
static_assert(
    !make_path_kernel_scene_stage_plan(true, true, 7u, 0u, 0u, 0u)
         .analytic_light_endpoints,
    "a zero analytic population must prune endpoint intersection and shading");
static_assert(make_path_kernel_scene_stage_plan(false, false, 0u, 0u, 3u, 0u)
            .traversal.primitives.triangles &&
                  !make_path_kernel_scene_stage_plan(false, false, 0u, 0u, 3u,
                                                     0u)
             .traversal.primitives.curves,
    "triangle-only scenes must not record curve stages");
static_assert(make_path_kernel_scene_stage_plan(false, false, 0u, 0u, 0u, 2u)
            .traversal.primitives.curves &&
                  !make_path_kernel_scene_stage_plan(false, false, 0u, 0u, 0u,
                                                     2u)
             .traversal.primitives.triangles,
    "curve-only scenes must not record triangle stages");
constexpr auto stageable_direct_light =
    make_path_kernel_scene_stage_plan(true, false, 0u, 1u, 1u, 0u);
static_assert(can_split_surface_tasks(true, false,
                                           stageable_direct_light));
static_assert(!can_split_surface_tasks(false, false,
                                            stageable_direct_light));
static_assert(!can_split_surface_tasks(true, true,
                                            stageable_direct_light));
static_assert(!can_split_surface_tasks(
    true, false,
    make_path_kernel_scene_stage_plan(true, false, 0u, 1u, 0u, 0u)));
static_assert(!can_split_surface_tasks(
    true, false,
    make_path_kernel_scene_stage_plan(true, false, 0u, 0u, 1u, 0u)));

// Exercise the same task group as PT with smaller child pools than the
// dispatch. The payload must survive relocation without a queue-specific ABI.
[[nodiscard]] bool check_task_capture(Device &device, Stream &stream) {
  namespace detail = psycles::render::detail;
  namespace sched = detail::scheduler;
  Coroutine<void(Buffer<unsigned>)> program = [](BufferUInt values) noexcept {
    const UInt x = dispatch_x();
    auto task = def<detail::DirectLightTaskCall>();
    task->pixel = x + 37u;
    task->shadow_mis_weight = cast<float>(x + 1u) / 32.0f;
    task->diffuse_depth = cast<std::uint16_t>(x + 2u);
    task->glossy_depth = cast<std::uint16_t>(x + 3u);
    task->volume_bounds_bounce = x + 11u;
    task->portal_depth = cast<std::uint16_t>(x + 5u);
    UInt scatter = 0u;
    UInt lighting = 0u;
    detail::await_surface_tasks(
        detail::PathCoroutineCutPolicy::staged, {},
        "material_commit",
        [&] {
          $suspend("prepare");
          scatter = task->diffuse_depth.cast<unsigned>() +
                    task->glossy_depth.cast<unsigned>();
        },
        [&] {
          const UInt pixel = task->pixel;
          $suspend("visibility");
          lighting = pixel + cast<unsigned>(task->shadow_mis_weight * 32.0f) +
                     task->volume_bounds_bounce + task->portal_depth.cast<unsigned>();
        });
    values.write(x, scatter + lighting);
  };
  constexpr unsigned count = 47u;
  auto values = device.create_buffer<unsigned>(count);
  for (auto capacity : {7u, 19u}) {
    sched::SchedulerFactoryConfig cfg;
    cfg.kind = sched::SchedulerKind::wavefront;
    cfg.frame_capacity = capacity;
    cfg.child_frame_capacity = 3u;
    cfg.block_size = 32u;
    auto quote = sched::quote_coro_scheduler_memory(device, program, cfg);
    auto scheduler = sched::make_coro_scheduler(device, program, cfg);
    if (quote != scheduler->planned_device_memory_usage()) { return false; }
    scheduler->finalize();
    std::array<unsigned, count> actual{};
    stream << values.copy_from(actual.data()) << synchronize();
    stream << (*scheduler)(values).dispatch(count)
           << values.copy_to(actual.data()) << synchronize();
    for (unsigned x = 0; x < count; ++x) {
      if (actual[x] != 6u * x + 59u) {
        std::cerr << "Surface task capture failed at " << x << " capacity "
                  << capacity << " result " << actual[x] << '\n';
        return false;
      }
    }
  }
  return true;
}

}// namespace

int main(int argc, char **argv) {
    const auto backend = std::string_view{argc > 1 ? argv[1] : "fallback"};

    std::array<std::uint32_t, cases.size()> expected{};
    for (auto index = std::size_t{0u}; index < cases.size(); ++index) {
        const auto &test = cases[index];
        const auto plan = make_direct_lighting_stage_plan(
            test.enabled, test.environment, test.emissive_meshes,
            test.analytic_lights);
        expected[index] = expected_mask(test);
        if (scene_stage_mask(test) != expected[index] ||
        plan.size() != static_cast<std::size_t>(std::popcount(
                           expected[index] & direct_lighting_bits))) {
      std::cerr << "Path-kernel scene plan mismatch at case " << index << '\n';
            return EXIT_FAILURE;
        }
    }

    Kernel1D write_plan = [](BufferUInt output) noexcept {
        for (auto index = std::size_t{0u}; index < cases.size(); ++index) {
            const auto test = cases[index];
      output.write(static_cast<std::uint32_t>(index), scene_stage_mask(test));
        }
    };

    Context context{argv[0]};
    auto device = context.create_device(backend);
    auto stream = device.create_stream();
    auto output = device.create_buffer<std::uint32_t>(cases.size());
    auto shader = device.compile(write_plan);
    std::vector<std::uint32_t> actual(cases.size());
    stream << shader(output).dispatch(1u) << output.copy_to(luisa::span{actual})
           << synchronize();
    if (!std::equal(actual.begin(), actual.end(), expected.begin())) {
        std::cerr << "Device-visible direct-light plan changed on " << backend
                  << '\n';
        return EXIT_FAILURE;
    }

    // Three equality predicates over one emitter-kind discriminant are
    // pairwise disjoint. They may therefore populate one typed LightSample-
    // equivalent state before a single post-merge receiving evaluator. The
    // host counter is structural: it proves the evaluator body was recorded
    // once, rather than once in every proposal arm.
    std::uint32_t recorded_receiving_evaluators = 0u;
    Kernel1D write_merged_light_sample =
        [&recorded_receiving_evaluators](BufferFloat4 values) noexcept {
            const auto kind = dispatch_x();
            auto light = DirectLightSampleState::empty();
            const auto accept = [&](Float3 direction,
                                    std::uint32_t shader_flags) noexcept {
                light.accept(
                    {.direction = direction,
                     .target_position = direction,
                     .light_normal = -direction,
                     .light_uv = make_float2(0.0f),
                     .barycentric = make_float2(0.0f),
                     .radiometric_weight = make_float3(1.0f),
                     .light_shader = make_float3(1.0f),
                     .pdf = 1.0f,
                     .normalization_pdf = 1.0f,
                     .distance = 1.0f,
                     .emitter_kind = kind,
                     .emitter_index = shader_flags,
                     .light_object = shader_flags,
                     .light_primitive = shader_flags + 1u,
                     .shader_flags = shader_flags,
                     .apply_mis = true,
                     .constant_light_shader = true,
                     .distant = false,
                     .valid = true});
            };
            $if(kind == 0u) {
                accept(make_float3(1.0f, 2.0f, 3.0f), 10u);
            };
            $if(kind == 1u) {
                accept(make_float3(4.0f, 5.0f, 6.0f), 20u);
            };
            $if(kind == 2u) {
                accept(make_float3(7.0f, 8.0f, 9.0f), 30u);
            };
            Float3 evaluated = make_float3(0.0f);
            $if(light.valid) {
                ++recorded_receiving_evaluators;
                evaluated = light.direction +
                            make_float3(cast<float>(light.shader_flags));
            };
            values.write(kind,
                         make_float4(evaluated,
                                     select(0.0f, 1.0f, light.valid)));
        };
    if (recorded_receiving_evaluators != 1u) {
        std::cerr << "Direct-light receiving evaluator was recorded "
                  << recorded_receiving_evaluators << " times on " << backend
                  << '\n';
        return EXIT_FAILURE;
    }
    auto merged_values = device.create_buffer<luisa::float4>(4u);
    auto merged_shader = device.compile(write_merged_light_sample);
    std::array<luisa::float4, 4u> merged_actual{};
    stream << merged_shader(merged_values).dispatch(4u)
           << merged_values.copy_to(luisa::span{merged_actual})
           << synchronize();
    constexpr auto merged_expected = std::array{
        luisa::float4{11.0f, 12.0f, 13.0f, 1.0f},
        luisa::float4{24.0f, 25.0f, 26.0f, 1.0f},
        luisa::float4{37.0f, 38.0f, 39.0f, 1.0f},
        luisa::float4{0.0f, 0.0f, 0.0f, 0.0f}};
    if (!std::equal(
            merged_actual.begin(), merged_actual.end(),
            merged_expected.begin(),
            [](const auto &lhs, const auto &rhs) noexcept {
                return lhs.x == rhs.x && lhs.y == rhs.y && lhs.z == rhs.z &&
                       lhs.w == rhs.w;
            })) {
        std::cerr << "One-hot direct-light sample merge changed on " << backend
                  << '\n';
        return EXIT_FAILURE;
    }

    // Light roulette is defined in the local light-sample domain. This case
    // survives with probability 0.2 there, but would be incorrectly rejected
    // (probability 0.08) if path throughput entered the roulette measure.
    LightSampleRouletteCallable light_sample_roulette =
        [](Float3 unshadowed, Float random, Float inverse_threshold) noexcept {
            const auto maximum = max(abs(unshadowed.x),
                                     max(abs(unshadowed.y), abs(unshadowed.z)));
            const auto probability = maximum * inverse_threshold;
            const auto roulette =
                (inverse_threshold > 0.0f) & (probability < 1.0f);
            const auto survives = (!roulette) | (random < probability);
            const auto inverse_probability = select(
                1.0f, 1.0f / max(probability, 1.0e-20f), roulette);
            return select(0.0f, inverse_probability, survives);
        };
    Kernel1D write_finalized_light =
        [light_sample_roulette](BufferFloat4 values) noexcept {
            const auto local_weight = make_float3(0.5f, 0.25f, 0.125f);
            const auto light_shader = make_float3(0.2f, 0.4f, 0.8f);
            const auto path_throughput = make_float3(0.1f, 0.2f, 0.4f);
            const auto finalized = finalize_direct_light_sample(
                light_sample_roulette, local_weight * light_shader,
                path_throughput, 0.1f, 2.0f);
            values.write(0u, make_float4(finalized, 1.0f));
        };
    auto finalized_light = device.create_buffer<luisa::float4>(1u);
    auto finalized_light_shader = device.compile(write_finalized_light);
    luisa::float4 finalized_light_actual{};
    stream << finalized_light_shader(finalized_light).dispatch(1u)
           << finalized_light.copy_to(&finalized_light_actual) << synchronize();
    constexpr auto finalized_light_expected =
        luisa::float4{0.05f, 0.1f, 0.2f, 1.0f};
    const auto finalized_matches =
        std::abs(finalized_light_actual.x - finalized_light_expected.x) <=
            1.0e-6f &&
        std::abs(finalized_light_actual.y - finalized_light_expected.y) <=
            1.0e-6f &&
        std::abs(finalized_light_actual.z - finalized_light_expected.z) <=
            1.0e-6f &&
        finalized_light_actual.w == finalized_light_expected.w;
    if (!finalized_matches) {
        std::cerr << "Direct-light roulette included path throughput on "
                  << backend << ": got " << finalized_light_actual.x << ", "
                  << finalized_light_actual.y << ", "
                  << finalized_light_actual.z << '\n';
        return EXIT_FAILURE;
    }

    using DirectLightTaskCall =
        psycles::render::detail::DirectLightTaskCall;
    // The shadow task carries path state. Hit batches live in the traversal
    // continuation, separate from both the input and the parent path.
    static_assert(offsetof(DirectLightTaskCall, volume_bounds_bounce) == 220u);
    const auto *task_type = luisa::compute::Type::of<DirectLightTaskCall>();
    const auto task_members = task_type->members();
    static_assert(sizeof(DirectLightTaskCall::diffuse_depth) == 2u);
    static_assert(sizeof(DirectLightTaskCall::glossy_depth) == 2u);
    static_assert(sizeof(DirectLightTaskCall::transparent_depth) == 2u);
    static_assert(sizeof(DirectLightTaskCall::portal_depth) == 2u);
    const std::array tail{
        Type::of<float>(), Type::of<std::uint16_t>(), Type::of<std::uint16_t>(),
        Type::of<std::uint16_t>(), Type::of<std::uint16_t>(),
        Type::of<luisa::uint>(), Type::of<luisa::uint>()};
    if (task_type->size() != 224u || task_members.size() != 34u ||
        !std::equal(tail.begin(), tail.end(), task_members.end() - tail.size()) ||
        std::any_of(task_members.begin(), task_members.end(), [](const Type *t) {
          return t->is_array() || t->is_structure();
        })) {
      std::cerr << "Direct-light shadow payload ABI or lifetime mismatch on "
                << backend << '\n';
      return EXIT_FAILURE;
    }
    if (!check_task_capture(device, stream)) { return EXIT_FAILURE; }
    return EXIT_SUCCESS;
}
