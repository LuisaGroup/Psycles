#pragma once

#include "../src/render/world/geometry/curve_ribbon_component.h"
#include "../src/render/shaders/context/shader_identity.h"
#include "../src/render/world/geometry/triangle_self_aliases.h"
#include "../src/render/world/geometry/triangle_self_map.h"
#include "../src/render/integrators/transport/surface/geometry/curve.h"
#include "../src/render/integrators/transport/surface/geometry/curve_primitive.h"
#include "../src/render/integrators/transport/traversal/scene.h"
#include "../src/render/schedule/queues/shadow_storage.h"
#include "../src/render/integrators/transport/subsurface/intersection.h"
#include "../src/render/world/curve.h"
#include "../src/render/integrators/transport/traversal/shadow_intersection.h"
#include "../src/render/world/geometry.h"
#include "../src/render/world/upload.h"

#include <psycles/render/integrators/transport/surface/ray.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <string>
#include <string_view>
#include <vector>

#include <luisa/luisa-compute.h>
#include <luisa/coro/schedulers/wavefront.h>
#include <luisa/dsl/coro_func.h>
#include <luisa/xir/instructions/if.h>
#include <luisa/xir/instructions/ray_query.h>
#include <luisa/xir/instructions/resource.h>
#include <luisa/xir/passes/dom_tree.h>
#include <luisa/xir/translators/ast2xir.h>

namespace traversal_xir_test {

using namespace luisa::compute;
using namespace psycles::render::detail;

struct TraversalXirShape {
  std::size_t instructions{};
  std::size_t callable_definitions{};
  std::size_t ray_query_loops{};
  std::size_t triangle_candidate_reads{};
  std::size_t procedural_candidate_reads{};
  std::size_t instance_transform_queries{};
  std::size_t resource_reads{};
  std::size_t control_point_reads{};
  std::size_t minimum_control_point_true_guard_depth{
      std::numeric_limits<std::size_t>::max()};
  std::size_t candidate_ray_reads{};
  std::size_t world_ray_reads{};
  std::size_t minimum_candidate_ray_true_guard_depth{
      std::numeric_limits<std::size_t>::max()};
};

[[nodiscard]] inline TraversalXirShape
traversal_xir_shape(const std::shared_ptr<SceneData> &scene,
                    SceneTraversalStagePlan plan, bool collect_shadow = false) {
  const auto traversal = make_scene_traversal_component(plan);
  Kernel1D shape = [scene, traversal,
                    collect_shadow](BufferUInt output) noexcept {
    const auto ray =
        make_ray(make_float3(0.0f), make_float3(0.0f, 0.0f, 1.0f), 0.0f, 10.0f);
    if (collect_shadow) {
      const auto batch = traversal->collect_shadow(
          scene, ray, 0xffu, ScenePrimitiveIdentity::invalid(),
          ScenePrimitiveIdentity::invalid(), luisa::make_uint2(~0u), 8u);
      output.write(0u, batch->count);
    } else {
      const auto hit = traversal->closest(scene, ray, 0xffu,
                                          ScenePrimitiveIdentity::invalid());
      output.write(0u, hit->inst);
    }
  };
  TraversalXirShape result;
  result.callable_definitions =
      shape.function()->function().custom_callables().size();
  auto module = luisa::compute::xir::ast_to_xir_translate(
      shape.function()->function(), {});
  for (auto *function : module->function_list()) {
    if (auto *definition = function->definition()) {
      const auto dominators = luisa::compute::xir::compute_dom_tree(
          function, {.compute_dominance_frontiers = false});
      std::vector<luisa::compute::xir::IfInst *> selections;
      definition->traverse_instructions(
          [&](luisa::compute::xir::Instruction *instruction) noexcept {
            if (instruction->isa<luisa::compute::xir::IfInst>()) {
              selections.emplace_back(
                  static_cast<luisa::compute::xir::IfInst *>(instruction));
            }
          });
      definition->traverse_instructions([&](luisa::compute::xir::Instruction
                                                *instruction) noexcept {
        const auto true_guard_depth = [&]() noexcept {
          auto depth = std::size_t{0u};
          for (auto *selection : selections) {
            depth += dominators.dominates(selection->true_block(),
                                          instruction->parent_block());
          }
          return depth;
        };
        ++result.instructions;
        result.ray_query_loops +=
            instruction->isa<luisa::compute::xir::RayQueryLoopInst>() ? 1u : 0u;
        if (instruction->isa<luisa::compute::xir::RayQueryObjectReadInst>()) {
          const auto *read =
              static_cast<const luisa::compute::xir::RayQueryObjectReadInst *>(
                  instruction);
          result.triangle_candidate_reads +=
              read->op() == luisa::compute::xir::RayQueryObjectReadOp::
                                RAY_QUERY_OBJECT_TRIANGLE_CANDIDATE_HIT
                  ? 1u
                  : 0u;
          result.procedural_candidate_reads +=
              read->op() == luisa::compute::xir::RayQueryObjectReadOp::
                                RAY_QUERY_OBJECT_PROCEDURAL_CANDIDATE_HIT
                  ? 1u
                  : 0u;
          if (read->op() == luisa::compute::xir::RayQueryObjectReadOp::
                                RAY_QUERY_OBJECT_CANDIDATE_OBJECT_SPACE_RAY) {
            ++result.candidate_ray_reads;
            result.minimum_candidate_ray_true_guard_depth =
                std::min(result.minimum_candidate_ray_true_guard_depth,
                         true_guard_depth());
          }
          result.world_ray_reads +=
              read->op() == luisa::compute::xir::RayQueryObjectReadOp::
                                RAY_QUERY_OBJECT_WORLD_SPACE_RAY
                  ? 1u
                  : 0u;
        }
        if (instruction->isa<luisa::compute::xir::ResourceQueryInst>()) {
          const auto *query =
              static_cast<const luisa::compute::xir::ResourceQueryInst *>(
                  instruction);
          result.instance_transform_queries +=
              query->op() == luisa::compute::xir::ResourceQueryOp::
                                 RAY_TRACING_INSTANCE_TRANSFORM
                  ? 1u
                  : 0u;
        }
        result.resource_reads +=
            instruction->isa<luisa::compute::xir::ResourceReadInst>() ? 1u : 0u;
        if (instruction->isa<luisa::compute::xir::ResourceReadInst>()) {
          const auto *read =
              static_cast<const luisa::compute::xir::ResourceReadInst *>(
                  instruction);
          if (read->op() ==
                  luisa::compute::xir::ResourceReadOp::BINDLESS_BUFFER_READ &&
              read->type() == Type::of<luisa::float4>()) {
            ++result.control_point_reads;
            result.minimum_control_point_true_guard_depth =
                std::min(result.minimum_control_point_true_guard_depth,
                         true_guard_depth());
          }
        }
      });
    }
  }
  return result;
}

} // namespace traversal_xir_test
