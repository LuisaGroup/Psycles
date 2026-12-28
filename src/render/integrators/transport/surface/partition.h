#pragma once

#include "../bidir/surface.h"

#include <psycles/render/shaders/closures/closure.h>

namespace psycles::render::detail::partitioned_bsdf {

struct Sample {
  luisa::float3 wo{};
  luisa::float3 weight{};
  luisa::float3 f_cos{};
  float pdf_w{};
  float roughness_sq{0.0f};
  bool is_delta{};
  bool is_rough{};
  bool is_bssrdf{};
  bool preserves_transparent_bg{};
  bool valid{};
  luisa::float3 bssrdf_albedo{};
  luisa::float3 bssrdf_radius{};
  luisa::float3 bssrdf_normal{};
  luisa::float3 portal_p{};
  float bssrdf_ior{1.4f};
  float bssrdf_roughness{0.0f};
  float bssrdf_anisotropy{0.0f};
  luisa::uint bssrdf_method{0u};
  luisa::uint bssrdf_table{0u};
  luisa::uint label{0u};
  bool is_portal{false};
  bool portal_teleported{false};
};

struct Evaluation {
  luisa::float3 f_rough{};
  float pdf_rough{};
  luisa::float3 f_smooth{};
  float pdf_smooth{};
};

} // namespace psycles::render::detail::partitioned_bsdf

LUISA_STRUCT(psycles::render::detail::partitioned_bsdf::Sample,
             wo, weight, f_cos, pdf_w, roughness_sq, is_delta, is_rough, is_bssrdf,
             preserves_transparent_bg, valid,
             bssrdf_albedo, bssrdf_radius, bssrdf_normal, portal_p, bssrdf_ior,
             bssrdf_roughness, bssrdf_anisotropy, bssrdf_method, bssrdf_table, label,
             is_portal, portal_teleported){};

LUISA_STRUCT(psycles::render::detail::partitioned_bsdf::Evaluation,
             f_rough, pdf_rough, f_smooth, pdf_smooth){};

namespace psycles::render::detail::partitioned_bsdf {

using namespace luisa::compute;

// Rough and smooth partitions share the original mixture PDF. Used by
// gradient-domain shifts and reservoir replay without either path layout.
[[nodiscard]] Bool closure_is_rough(
    const shaders::ClosurePool &pool,
    UInt idx,
    Float roughness_threshold) noexcept;

void classify(
    const shaders::ClosurePool &pool,
    Float roughness_threshold,
    Bool &has_any_bsdf,
    Bool &has_any_bssrdf,
    Bool &is_pure_rough_surface) noexcept;

[[nodiscard]] Var<Sample> sample(
    const bidir::BidirSurfaceContext &ctx,
    shaders::ShaderData &sd,
    const shaders::ClosurePool &pool,
    Float3 u3,
    Float roughness_threshold,
    const shaders::TransformState *transforms = nullptr) noexcept;

[[nodiscard]] Var<bidir::BidirBsdfEval> evaluate_partition(
    const bidir::BidirSurfaceContext &ctx,
    shaders::ShaderData &sd,
    const shaders::ClosurePool &pool,
    Float3 wo,
    Bool want_rough,
    Float roughness_threshold,
    UInt light_shader_flags = UInt{shaders::shader_use_mis},
    UInt light_object = UInt{bidir::kInvalidId},
    const bidir::SurfaceHistory *history = nullptr,
    const bidir::SurfaceHistory::Limits *limits = nullptr,
    const Bool &apply_limits = Bool{true}) noexcept;

[[nodiscard]] Var<Evaluation> evaluate_both(
    const bidir::BidirSurfaceContext &ctx,
    shaders::ShaderData &sd,
    const shaders::ClosurePool &pool,
    Float3 wo,
    Float roughness_threshold,
    UInt light_shader_flags = UInt{shaders::shader_use_mis},
    UInt light_object = UInt{bidir::kInvalidId},
    const bidir::SurfaceHistory *history = nullptr,
    const bidir::SurfaceHistory::Limits *limits = nullptr,
    const Bool &apply_limits = Bool{true}) noexcept;

} // namespace psycles::render::detail::partitioned_bsdf
