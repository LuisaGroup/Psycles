/* SPDX-FileCopyrightText: 2011-2024 Blender Foundation
 * SPDX-FileCopyrightText: 2023 Blender Authors
 * SPDX-License-Identifier: Apache-2.0 */

#pragma once

#include "../context/evaluation.h"

namespace psycles::luisa_backend::cycles_svm::detail {

// Standalone surface closure instructions. Each reader consumes its entire
// payload before any visibility, capability or allocation early return.
/* Cycles 5.2.1 svm_node_closure_bsdf standalone BSSRDF case. The cursor is
 * positioned at the first SVMNodeBssrdfData word and advances exactly eight
 * words, independent of allocation success. */
void node_bssrdf(Cursor &cursor, Stack &stack,
                 luisa::compute::Expr<std::uint32_t> type,
                 luisa::compute::Expr<luisa::float3> closure_weight,
                 luisa::compute::Expr<float> mix_weight,
                 ShaderData &shader_data, const PathState &path_state) noexcept;

/* Exact Cycles 5.2.1 standalone Hair Reflection/Transmission SVM
 * transition. The cursor consumes exactly one SVMNodeHairBsdfData record. */
void node_hair(Cursor &cursor, Stack &stack,
               luisa::compute::Expr<std::uint32_t> type,
               luisa::compute::Expr<luisa::float3> closure_weight,
               luisa::compute::Expr<float> mix_weight,
               ShaderData &shader_data) noexcept;

void node_measured(const KernelGlobals &globals, Cursor &cursor, Stack &stack,
                   luisa::compute::Expr<luisa::float3> weight,
                   luisa::compute::Expr<float> mix_weight, ShaderData &sd,
                   const PathState &path) noexcept;

/* Exact Cycles 5.2.1 standalone Ray Portal SVM transition. The cursor
 * consumes exactly one SVMNodeRayPortalBsdfData record. */
void node_ray_portal(Cursor &cursor, Stack &stack,
                     luisa::compute::Expr<luisa::float3> closure_weight,
                     luisa::compute::Expr<float> mix_weight,
                     ShaderData &shader_data) noexcept;

void node_scattering(Cursor &cursor, Stack &stack, luisa::compute::Expr<unsigned> type,
                     luisa::compute::Expr<luisa::float3> weight, luisa::compute::Expr<float> mix,
                     ShaderData &sd, luisa::compute::Expr<unsigned> path_flags = 0u) noexcept;

/* Cycles 5.2.1 standalone Microfiber Sheen and Ashikhmin Velvet cases. The
 * cursor consumes exactly one SVMNodeSimpleBsdfData record. */
void node_sheen(const KernelGlobals &kernel_globals, Cursor &cursor,
                Stack &stack, luisa::compute::Expr<std::uint32_t> type,
                luisa::compute::Expr<luisa::float3> closure_weight,
                luisa::compute::Expr<float> mix_weight,
                ShaderData &shader_data) noexcept;

/* Exact Cycles 5.2.1 standalone Diffuse/Glossy Toon SVM transition. The
 * cursor consumes exactly one SVMNodeToonBsdfData record. */
void node_toon(const KernelGlobals &kernel_globals, Cursor &cursor,
               Stack &stack, luisa::compute::Expr<std::uint32_t> type,
               luisa::compute::Expr<luisa::float3> closure_weight,
               luisa::compute::Expr<float> mix_weight, ShaderData &shader_data,
               const PathState &path_state) noexcept;

void node_glass_bsdf(const KernelGlobals& kernel_globals, Cursor& cursor,
                     Stack& stack,
                     luisa::compute::Expr<std::uint32_t> input_type,
                     luisa::compute::Expr<float> mix_weight,
                     ShaderData& shader_data,
                     const PathState& path_state) noexcept;

void node_glossy_bsdf(const KernelGlobals& kernel_globals, Cursor& cursor,
                      Stack& stack,
                      luisa::compute::Expr<std::uint32_t> input_type,
                      luisa::compute::Expr<float> mix_weight,
                      luisa::compute::Expr<luisa::float3> closure_weight,
                      ShaderData& shader_data,
                      const PathState& path_state) noexcept;

void node_refraction_bsdf(const KernelGlobals& kernel_globals, Cursor& cursor,
                          Stack& stack,
                          luisa::compute::Expr<std::uint32_t> input_type,
                          luisa::compute::Expr<float> mix_weight,
                          luisa::compute::Expr<luisa::float3> closure_weight,
                          ShaderData& shader_data,
                          const PathState& path_state) noexcept;

void node_metallic_bsdf(const KernelGlobals& kernel_globals, Cursor& cursor,
                        Stack& stack,
                        luisa::compute::Expr<std::uint32_t> input_type,
                        luisa::compute::Expr<float> mix_weight,
                        ShaderData& shader_data,
                        const PathState& path_state) noexcept;

} // namespace psycles::luisa_backend::cycles_svm::detail
