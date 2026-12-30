/* SPDX-FileCopyrightText: 2011-2022 Blender Foundation
 *
 * SPDX-License-Identifier: Apache-2.0 */

#pragma once

#include <psycles/render/shaders/closures/parameters.h>
#include <psycles/render/spectra/value.h>

#include <cstddef>
#include <cstdint>
#include <optional>

#include <luisa/core/stl/vector.h>
#include <luisa/dsl/local.h>

namespace psycles::render::shaders {

/* Cycles kernel/types.h::MAX_CLOSURE. Scene analysis may instantiate a
 * smaller live pool, but the semantic allocation domain never exceeds this
 * ABI limit. */
inline constexpr std::size_t maximum_closure_capacity = 64u;

/* Device-local realization of ShaderData::closure[], num_closure and
 * num_closure_left. Ordinary closures grow from the front of one pool;
 * extra payloads occupy its tail, exactly as in Cycles. The 80-byte HIP
 * records retain Cycles' field offsets, with pointer fields projected as
 * pool-slot indices. Only initialized fields of live records are observable. */
class ClosurePool final {
public:
  enum class ExtraPayload { microfacet, huang_hair, chiang_tints };

  struct Allocation {
    luisa::compute::UInt index;
    luisa::compute::Bool valid;
  };

  struct Options {
    bool may_have_thin_film{true};
    bool may_have_anisotropic_microfacet{true};
    bool may_have_custom_generalized_schlick{true};
    bool may_have_positive_exponent{true};
    bool may_have_extra_fresnel{true};
    bool outline_transparent_merge{false};
    std::uint32_t spectral_dim{0u};
    // A spectral renderer can evaluate RGB-only material graphs. Those
    // graphs decode reflectance directly and never override it with an SPD.
    bool may_have_spectral_weights{true};
    bool compact_64b_slots{false};
  };

private:
  std::size_t _capacity;
  Options _options;
  std::uint32_t _slot_vec4s;
  // Small pools (by default one full slot or two compact slots)
  // keep every 16-byte slot vector in SSA registers and leave the Local<T>
  // optionals disengaged so no local-memory alloca is emitted. Larger pools
  // retain the dynamically indexed Local<T> arrays.
  std::optional<luisa::compute::Local<luisa::uint4>> _storage;
  luisa::vector<luisa::compute::Local<luisa::float4>> _spectral_weight_chunks;
  std::optional<luisa::compute::Local<luisa::uint>> _spectral_weight_valid;
  luisa::vector<luisa::compute::UInt4> _ssa_storage;
  luisa::vector<luisa::compute::Float4> _ssa_spectral_chunks;
  luisa::vector<luisa::compute::UInt> _ssa_spectral_valid;
  luisa::compute::UInt _count;
  luisa::compute::UInt _left;

  [[nodiscard]] bool _ssa_mode() const noexcept {
    return !_ssa_storage.empty();
  }
  [[nodiscard]] std::uint32_t spectral_chunk_count() const noexcept {
    const auto chunks = (_options.spectral_dim + 3u) / 4u;
    return chunks != 0u ? chunks : 1u;
  }
  [[nodiscard]] bool has_spectral_storage() const noexcept {
    return is_spectral() &&
           (_ssa_mode()
                ? !_ssa_spectral_chunks.empty()
                : (_spectral_weight_valid.has_value() &&
                   !_spectral_weight_chunks.empty()));
  }
  [[nodiscard]] luisa::compute::Expr<std::uint32_t> slot_storage_index(
      luisa::compute::Expr<std::uint32_t> slot,
      std::uint32_t vec_index) const noexcept;
  [[nodiscard]] luisa::compute::UInt4 load_vec4(
      luisa::compute::Expr<std::uint32_t> slot,
      std::uint32_t vec_index) const noexcept;
  void store_vec4(luisa::compute::Expr<std::uint32_t> slot,
                  std::uint32_t vec_index,
                  luisa::compute::Expr<luisa::uint4> value) noexcept;
  [[nodiscard]] luisa::compute::UInt load_word(
      luisa::compute::Expr<std::uint32_t> slot,
      std::uint32_t byte_offset) const noexcept;
  void store_word(luisa::compute::Expr<std::uint32_t> slot,
                  std::uint32_t byte_offset,
                  luisa::compute::Expr<std::uint32_t> value) noexcept;
  [[nodiscard]] luisa::compute::Float load_float(
      luisa::compute::Expr<std::uint32_t> slot,
      std::uint32_t byte_offset) const noexcept;
  void store_float(luisa::compute::Expr<std::uint32_t> slot,
                   std::uint32_t byte_offset,
                   luisa::compute::Expr<float> value) noexcept;
  [[nodiscard]] luisa::compute::Float3 load_float3(
      luisa::compute::Expr<std::uint32_t> slot,
      std::uint32_t byte_offset) const noexcept;
  void store_float3(luisa::compute::Expr<std::uint32_t> slot,
                    std::uint32_t byte_offset,
                    luisa::compute::Expr<luisa::float3> value) noexcept;
  [[nodiscard]] luisa::compute::UInt load_spectral_valid(
      luisa::compute::Expr<std::uint32_t> index) const noexcept;
  void store_spectral_valid(
      luisa::compute::Expr<std::uint32_t> index,
      luisa::compute::Expr<std::uint32_t> value) noexcept;
  [[nodiscard]] luisa::compute::Float4 load_spectral_chunk(
      luisa::compute::Expr<std::uint32_t> index,
      std::uint32_t chunk) const noexcept;
  void store_spectral_chunk(
      luisa::compute::Expr<std::uint32_t> index,
      std::uint32_t chunk,
      luisa::compute::Expr<luisa::float4> value) noexcept;

public:
  explicit ClosurePool(std::size_t capacity) noexcept;
  ClosurePool(std::size_t capacity, Options options) noexcept;
  ClosurePool(const ClosurePool &) = delete;
  ClosurePool(ClosurePool &&) = delete;
  ClosurePool &operator=(const ClosurePool &) = delete;
  ClosurePool &operator=(ClosurePool &&) = delete;

  [[nodiscard]] std::size_t capacity() const noexcept;
  [[nodiscard]] const Options &options() const noexcept { return _options; }
  [[nodiscard]] luisa::compute::UInt count() const noexcept;
  [[nodiscard]] luisa::compute::UInt left() const noexcept;

  // Cycles num_closure = 0; num_closure_left = max_closures. Old ordinary
  // and extra payload bytes become unreachable; neither is zero-filled.
  void reset() noexcept;

  [[nodiscard]] Allocation
  allocate(luisa::compute::Expr<std::uint32_t> type,
           luisa::compute::Expr<luisa::float3> weight) noexcept;
  /* Exact closure_alloc_extra transition. Extra records consume tail slots
   * without increasing count. Failure atomically rolls back the immediately
   * preceding ordinary allocation identified by owner. */
  [[nodiscard]] luisa::compute::Bool
  allocate_extra(const Allocation &owner,
                 luisa::compute::Expr<std::uint32_t> slot_count,
                 ExtraPayload payload = ExtraPayload::microfacet) noexcept;
  /* Exact inverse of a successful ordinary+extra allocation. This is used by
   * Huang setup when an ellipse hit lies outside its projected radius. */
  void rollback_with_extra(
      const Allocation &owner,
      luisa::compute::Expr<std::uint32_t> extra_slot_count) noexcept;
  void set_type(luisa::compute::Expr<std::uint32_t> index,
                luisa::compute::Expr<std::uint32_t> type) noexcept;
  void set_weight(luisa::compute::Expr<std::uint32_t> index,
                  luisa::compute::Expr<luisa::float3> weight) noexcept;
  void set_weight_and_type(luisa::compute::Expr<std::uint32_t> index,
                           luisa::compute::Expr<luisa::float3> weight,
                           luisa::compute::Expr<std::uint32_t> type) noexcept;
  void add_weight(luisa::compute::Expr<std::uint32_t> index,
                  luisa::compute::Expr<luisa::float3> weight) noexcept;
  void set_sample_weight(luisa::compute::Expr<std::uint32_t> index,
                         luisa::compute::Expr<float> sample_weight) noexcept;
  void add_sample_weight(luisa::compute::Expr<std::uint32_t> index,
                         luisa::compute::Expr<float> sample_weight) noexcept;
  void set_normal(luisa::compute::Expr<std::uint32_t> index,
                  luisa::compute::Expr<luisa::float3> normal) noexcept;
  void set_sample_weight_and_normal(
      luisa::compute::Expr<std::uint32_t> index,
      luisa::compute::Expr<float> sample_weight,
      luisa::compute::Expr<luisa::float3> normal) noexcept;
  void set_volume_henyey_greenstein(luisa::compute::Expr<std::uint32_t> index,
                                   luisa::compute::Expr<float> g) noexcept;
  void set_volume_draine(luisa::compute::Expr<std::uint32_t> index,
                        luisa::compute::Expr<float> g,
                        luisa::compute::Expr<float> alpha) noexcept;
  void set_volume_fournier_forand(luisa::compute::Expr<std::uint32_t> index,
                                 luisa::compute::Expr<luisa::float3> coefficients) noexcept;
  void set_oren_nayar_param(luisa::compute::Expr<std::uint32_t> index,
                            const OrenNayarParam &param) noexcept;
  void set_sheen_param(luisa::compute::Expr<std::uint32_t> index,
                       const SheenParam &param) noexcept;
  void set_velvet_param(luisa::compute::Expr<std::uint32_t> index,
                        const VelvetParam &param) noexcept;
  void set_scattering(luisa::compute::Expr<std::uint32_t> index, const ScatteringParam &param) noexcept;
  [[nodiscard]] ScatteringParam scattering(luisa::compute::Expr<std::uint32_t> index) const noexcept;
  void set_measured(luisa::compute::Expr<std::uint32_t> index,
                    luisa::compute::Expr<std::uint32_t> offset,
                    luisa::compute::Expr<luisa::float3> tangent) noexcept;
  void set_toon_param(luisa::compute::Expr<std::uint32_t> index,
                      const ToonParam &param) noexcept;
  void set_ray_portal_param(luisa::compute::Expr<std::uint32_t> index,
                            const RayPortalParam &param) noexcept;
  void set_hair_param(luisa::compute::Expr<std::uint32_t> index,
                      const HairParam &param) noexcept;
  void set_chiang_hair_tints(luisa::compute::Expr<std::uint32_t> index,
                             const ChiangHairTints &tints) noexcept;
  void set_chiang_hair_param(luisa::compute::Expr<std::uint32_t> index,
                             const ChiangHairParam &param) noexcept;
  void set_huang_hair(luisa::compute::Expr<std::uint32_t> index,
                      const HuangHairParam &param,
                      const HuangHairExtra &extra) noexcept;
  void set_bssrdf_param(luisa::compute::Expr<std::uint32_t> index,
                        const BssrdfParam &param) noexcept;
  void set_microfacet_param(luisa::compute::Expr<std::uint32_t> index,
                            const MicrofacetParam &param) noexcept;
  // Only for the flipped thin-glass lobe. No extra closure or tail slot.
  void set_thin_glass_scatter(luisa::compute::Expr<std::uint32_t> index,
                              luisa::compute::Expr<float> albedo) noexcept;
  [[nodiscard]] luisa::compute::Float
  thin_glass_scatter(luisa::compute::Expr<std::uint32_t> index) const noexcept;
  void blur_microfacet_roughness(luisa::compute::Expr<std::uint32_t> index,
                                 luisa::compute::Expr<float> roughness) noexcept;
  void
  set_generalized_schlick(luisa::compute::Expr<std::uint32_t> index,
                          const FresnelGeneralizedSchlick &fresnel) noexcept;
  void set_fresnel_conductor(luisa::compute::Expr<std::uint32_t> index,
                             const FresnelConductor &fresnel) noexcept;
  void set_fresnel_f82_tint(luisa::compute::Expr<std::uint32_t> index,
                            const FresnelF82Tint &fresnel) noexcept;
  void set_left(luisa::compute::Expr<std::uint32_t> left) noexcept;
  [[nodiscard]] std::uint32_t spectral_dim() const noexcept {
    return _options.spectral_dim;
  }
  [[nodiscard]] bool is_spectral() const noexcept {
    return _options.spectral_dim > 0u;
  }
  void set_spectral_weight(
      luisa::compute::Expr<std::uint32_t> index,
      const SampledSpectrum &weight) noexcept;
  [[nodiscard]] luisa::compute::Bool has_spectral_weight(
      luisa::compute::Expr<std::uint32_t> index) const noexcept;
  [[nodiscard]] SampledSpectrum spectral_weight(
      luisa::compute::Expr<std::uint32_t> index) const noexcept;

  [[nodiscard]] luisa::compute::UInt
  closure_type(luisa::compute::Expr<std::uint32_t> index) const noexcept;
  [[nodiscard]] luisa::compute::Float
  closure_sample_weight(luisa::compute::Expr<std::uint32_t> index) const noexcept;
  [[nodiscard]] ShaderClosureCommon
  common(luisa::compute::Expr<std::uint32_t> index) const noexcept;
  [[nodiscard]] ShaderVolumeClosureCommon
  volume_common(luisa::compute::Expr<std::uint32_t> index) const noexcept;
  [[nodiscard]] luisa::compute::Float
  volume_henyey_greenstein_g(luisa::compute::Expr<std::uint32_t> index) const noexcept;
  [[nodiscard]] luisa::compute::Float2
  volume_draine_parameters(luisa::compute::Expr<std::uint32_t> index) const noexcept;
  [[nodiscard]] luisa::compute::Float3
  volume_fournier_forand_coefficients(luisa::compute::Expr<std::uint32_t> index) const noexcept;
  // Only initialized phase-specific parameters are read. Unused lanes are
  // not ShaderClosure::N and have no volume meaning.
  [[nodiscard]] luisa::compute::Float3
  volume_phase_parameters(luisa::compute::Expr<std::uint32_t> index) const noexcept;
  // volume_shader_merge_closures: stable removal, without refunding left.
  void merge_volume_closures() noexcept;
  [[nodiscard]] OrenNayarClosure
  oren_nayar(luisa::compute::Expr<std::uint32_t> index) const noexcept;
  [[nodiscard]] SheenClosure
  sheen(luisa::compute::Expr<std::uint32_t> index) const noexcept;
  [[nodiscard]] VelvetClosure
  velvet(luisa::compute::Expr<std::uint32_t> index) const noexcept;
  [[nodiscard]] MeasuredClosure
  measured(luisa::compute::Expr<std::uint32_t> index) const noexcept;
  [[nodiscard]] ToonClosure
  toon(luisa::compute::Expr<std::uint32_t> index) const noexcept;
  [[nodiscard]] RayPortalClosure
  ray_portal(luisa::compute::Expr<std::uint32_t> index) const noexcept;
  [[nodiscard]] HairClosure
  hair(luisa::compute::Expr<std::uint32_t> index) const noexcept;
  [[nodiscard]] ChiangHairClosure
  chiang_hair(luisa::compute::Expr<std::uint32_t> index) const noexcept;
  [[nodiscard]] HuangHairClosure
  huang_hair(luisa::compute::Expr<std::uint32_t> index) const noexcept;
  [[nodiscard]] BssrdfClosure
  bssrdf(luisa::compute::Expr<std::uint32_t> index) const noexcept;
  [[nodiscard]] MicrofacetParam
  microfacet_param(luisa::compute::Expr<std::uint32_t> index) const noexcept;
  [[nodiscard]] FresnelGeneralizedSchlick generalized_schlick(
      luisa::compute::Expr<std::uint32_t> index) const noexcept;
  [[nodiscard]] MicrofacetClosure
  microfacet(luisa::compute::Expr<std::uint32_t> index) const noexcept;
  [[nodiscard]] MicrofacetConductorClosure microfacet_conductor(
      luisa::compute::Expr<std::uint32_t> index) const noexcept;
  [[nodiscard]] MicrofacetF82TintClosure
  microfacet_f82_tint(luisa::compute::Expr<std::uint32_t> index) const noexcept;
};

} // namespace psycles::render::shaders
