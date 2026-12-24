/* SPDX-FileCopyrightText: 2011-2022 Blender Foundation
 *
 * SPDX-License-Identifier: Apache-2.0 */

#include "../render/surfaces/bssrdf.h"
#include "cycles_svm_closure_layout.h"
#include "../render/surfaces/hair.h"
#include "../render/shaders/context/evaluation.h"
#include "../render/surfaces/microfacet.h"
#include "../render/surfaces/measured.h"
#include "../render/surfaces/scattering.h"
#include "cycles_svm_principled.h"
#include "cycles_svm_principled_hair.h"
#include "../render/surfaces/ray_portal.h"
#include "../render/surfaces/sheen.h"
#include "../render/surfaces/simple_closure.h"
#include "../render/surfaces/toon.h"

#include <psycles/luisa/native_vector_math.h>

#include <algorithm>
#include <cstddef>
#include <cstdlib>
#include <cstring>

#include <luisa/dsl/sugar.h>

namespace psycles::luisa_backend::cycles_svm {

using namespace luisa::compute;
using namespace compiler::cycles_svm;
namespace layout = detail::closure_layout;

// Slot 0 cannot be an extra because the owning closure is allocated first.
// Keep its index in the unused tail of the native 80-byte Chiang slot.
static constexpr auto chiang_tint_slot = layout::ChiangHairBSDF_sizeof;
static_assert(chiang_tint_slot + sizeof(std::uint32_t) <= layout::ShaderClosure_sizeof);
static constexpr auto closure_vec4s = layout::ShaderClosure_sizeof / 16u;
static_assert(layout::ShaderClosure_sizeof % 16u == 0u);

namespace {

// Runtime-tunable kill switch / threshold for registerizing small closure
// pools. 0 forces the legacy Local<T> arrays for A/B measurement; values up
// to 4 are allowed (VGPR occupancy cliffs must be evaluated empirically).
[[nodiscard]] std::uint32_t parse_closure_pool_ssa_max_slots(
    const char *name, std::uint32_t default_value) noexcept {
  const auto *raw = std::getenv(name);
  if (raw == nullptr || *raw < '0' || *raw > '9') {
    return default_value;
  }
  char *end = nullptr;
  const auto parsed = std::strtoul(raw, &end, 10);
  if (end == raw || *end != '\0') {
    return default_value;
  }
  return parsed > 4ul ? 4u : static_cast<std::uint32_t>(parsed);
}

[[nodiscard]] std::uint32_t closure_pool_ssa_max_slots(
    bool compact_64b_slots) noexcept {
  // Non-compact 80-96B pools (20-24 regs/slot) default to 1-slot SSA to avoid
  // OptiX/megakernel frame bloat when nested pools coexist in one kernel;
  // compact 64B surface pools (16 regs/slot) default to 2-slot SSA.
  static const auto full_limit = parse_closure_pool_ssa_max_slots(
      "PSYCLES_CLOSURE_POOL_SSA_MAX_SLOTS", 1u);
  static const auto compact_limit = parse_closure_pool_ssa_max_slots(
      "PSYCLES_CLOSURE_POOL_SSA_MAX_COMPACT_SLOTS", 2u);
  return compact_64b_slots ? compact_limit : full_limit;
}

}// namespace

ClosurePool::ClosurePool(std::size_t capacity) noexcept
    : ClosurePool{capacity, Options{}} {}

ClosurePool::ClosurePool(std::size_t capacity, Options options) noexcept
    : _capacity{std::min(capacity, maximum_closure_capacity)},
      _options{options},
      _slot_vec4s{_options.compact_64b_slots
                      ? 4u
                      : static_cast<std::uint32_t>(closure_vec4s)},
      _count{0u},
      _left{static_cast<std::uint32_t>(_capacity)} {
  const auto slots = std::max(_capacity, std::size_t{1u});
  const auto ssa_limit =
      closure_pool_ssa_max_slots(_options.compact_64b_slots);
  if (ssa_limit != 0u && _capacity <= ssa_limit) {
    const auto total_vec4s = slots * _slot_vec4s;
    _ssa_storage.reserve(total_vec4s);
    for (std::size_t i = 0u; i < total_vec4s; ++i) {
      _ssa_storage.emplace_back(make_uint4(0u));
    }
    if (is_spectral()) {
      const auto chunk_count =
          static_cast<std::size_t>(spectral_chunk_count());
      const auto total_chunks = chunk_count * slots;
      _ssa_spectral_chunks.reserve(total_chunks);
      for (std::size_t i = 0u; i < total_chunks; ++i) {
        _ssa_spectral_chunks.emplace_back(make_float4(0.0f));
      }
      _ssa_spectral_valid.reserve(slots);
      for (std::size_t i = 0u; i < slots; ++i) {
        _ssa_spectral_valid.emplace_back(0u);
      }
    }
    return;
  }
  _storage.emplace(slots * _slot_vec4s);
  if (is_spectral()) {
    const std::uint32_t chunk_count = spectral_chunk_count();
    _spectral_weight_chunks.reserve(chunk_count);
    for (std::uint32_t c = 0u; c < chunk_count; ++c) {
      _spectral_weight_chunks.emplace_back(slots);
    }
    _spectral_weight_valid.emplace(slots);
  }
}

Expr<std::uint32_t> ClosurePool::slot_storage_index(
    Expr<std::uint32_t> slot, std::uint32_t vec_index) const noexcept {
  LUISA_ASSERT(
      vec_index < _slot_vec4s,
      "ClosurePool vec4 index {} exceeds slot stride {} (byte offset {}).",
      vec_index, _slot_vec4s, vec_index * 16u);
  if (_capacity <= 1u) {
    return Expr<std::uint32_t>{vec_index};
  }
  if (const auto c = detail::try_const_uint(slot)) {
    return Expr<std::uint32_t>{*c * _slot_vec4s + vec_index};
  }
  if (_slot_vec4s == 4u) {
    return (slot << 2u) + vec_index;
  }
  return slot * _slot_vec4s + vec_index;
}

UInt4 ClosurePool::load_vec4(Expr<std::uint32_t> slot,
                             std::uint32_t vec_index) const noexcept {
  if (_ssa_mode()) {
    const auto capacity = static_cast<std::uint32_t>(_capacity);
    if (capacity <= 1u) {
      return _ssa_storage[vec_index];
    }
    if (const auto c = detail::try_const_uint(slot)) {
      if (*c >= capacity) {
        return luisa::compute::make_uint4(0u);
      }
      return _ssa_storage[*c * _slot_vec4s + vec_index];
    }
    UInt4 result = _ssa_storage[vec_index];
    for (std::uint32_t s = 1u; s < capacity; ++s) {
      result = select(result,
                      _ssa_storage[s * _slot_vec4s + vec_index],
                      slot == s);
    }
    return result;
  }
  if (_capacity > 1u) {
    if (const auto c = detail::try_const_uint(slot)) {
      if (*c >= _capacity) {
        return luisa::compute::make_uint4(0u);
      }
    }
  }
  return (*_storage)[slot_storage_index(slot, vec_index)];
}

void ClosurePool::store_vec4(Expr<std::uint32_t> slot,
                             std::uint32_t vec_index,
                             Expr<luisa::uint4> value) noexcept {
  if (_ssa_mode()) {
    const auto capacity = static_cast<std::uint32_t>(_capacity);
    if (capacity <= 1u) {
      _ssa_storage[vec_index] = value;
      return;
    }
    if (const auto c = detail::try_const_uint(slot)) {
      if (*c < capacity) {
        _ssa_storage[*c * _slot_vec4s + vec_index] = value;
      }
      return;
    }
    for (std::uint32_t s = 0u; s < capacity; ++s) {
      auto &dst = _ssa_storage[s * _slot_vec4s + vec_index];
      dst = select(dst, value, slot == s);
    }
    return;
  }
  if (_capacity > 1u) {
    if (const auto c = detail::try_const_uint(slot)) {
      if (*c >= _capacity) {
        return;
      }
    }
  }
  (*_storage)[slot_storage_index(slot, vec_index)] = value;
}

UInt ClosurePool::load_word(Expr<std::uint32_t> slot,
                            std::uint32_t byte_offset) const noexcept {
  const auto vec_offset = static_cast<std::uint32_t>(byte_offset / 16u);
  const auto lane = static_cast<std::uint32_t>((byte_offset / 4u) & 3u);
  if (_ssa_mode()) {
    const auto capacity = static_cast<std::uint32_t>(_capacity);
    const auto lane_of = [lane](const UInt4 &v) noexcept -> UInt {
      switch (lane) {
        case 0u: return v.x;
        case 1u: return v.y;
        case 2u: return v.z;
        default: return v.w;
      }
    };
    if (capacity <= 1u) {
      return lane_of(_ssa_storage[vec_offset]);
    }
    if (const auto c = detail::try_const_uint(slot)) {
      if (*c >= capacity) {
        return 0u;
      }
      return lane_of(_ssa_storage[*c * _slot_vec4s + vec_offset]);
    }
    UInt result = 0u;
    for (std::uint32_t s = 0u; s < capacity; ++s) {
      result = select(
          result,
          lane_of(_ssa_storage[s * _slot_vec4s + vec_offset]),
          slot == s);
    }
    return result;
  }
  if (_capacity > 1u) {
    if (const auto c = detail::try_const_uint(slot)) {
      if (*c >= _capacity) {
        return 0u;
      }
    }
  }
  return (*_storage)[slot_storage_index(slot, vec_offset)][lane];
}

void ClosurePool::store_word(Expr<std::uint32_t> slot,
                             std::uint32_t byte_offset,
                             Expr<std::uint32_t> value) noexcept {
  const auto vec_offset = static_cast<std::uint32_t>(byte_offset / 16u);
  const auto lane = static_cast<std::uint32_t>((byte_offset / 4u) & 3u);
  if (_ssa_mode()) {
    const auto capacity = static_cast<std::uint32_t>(_capacity);
    // Rebuild the whole uint4 so XIR sees full-value stores on the SSA slot
    // locals; single-lane swizzle writes would lower to GEPs and block
    // mem2reg promotion.
    const auto write_lane = [lane](UInt4 &dst,
                                   Expr<std::uint32_t> lane_value,
                                   Bool mask) noexcept {
      switch (lane) {
        case 0u:
          dst = make_uint4(select(dst.x, lane_value, mask),
                           dst.y, dst.z, dst.w);
          break;
        case 1u:
          dst = make_uint4(dst.x, select(dst.y, lane_value, mask),
                           dst.z, dst.w);
          break;
        case 2u:
          dst = make_uint4(dst.x, dst.y,
                           select(dst.z, lane_value, mask), dst.w);
          break;
        default:
          dst = make_uint4(dst.x, dst.y, dst.z,
                           select(dst.w, lane_value, mask));
          break;
      }
    };
    if (capacity <= 1u) {
      write_lane(_ssa_storage[vec_offset], value, true);
      return;
    }
    if (const auto c = detail::try_const_uint(slot)) {
      if (*c < capacity) {
        write_lane(_ssa_storage[*c * _slot_vec4s + vec_offset],
                   value, true);
      }
      return;
    }
    for (std::uint32_t s = 0u; s < capacity; ++s) {
      write_lane(_ssa_storage[s * _slot_vec4s + vec_offset],
                 value, slot == s);
    }
    return;
  }
  if (_capacity > 1u) {
    if (const auto c = detail::try_const_uint(slot)) {
      if (*c >= _capacity) {
        return;
      }
    }
  }
  (*_storage)[slot_storage_index(slot, vec_offset)][lane] = value;
}

Float ClosurePool::load_float(Expr<std::uint32_t> slot,
                              std::uint32_t byte_offset) const noexcept {
  return load_word(slot, byte_offset).as<float>();
}

void ClosurePool::store_float(Expr<std::uint32_t> slot,
                              std::uint32_t byte_offset,
                              Expr<float> value) noexcept {
  store_word(slot, byte_offset, value.as<luisa::uint>());
}

Float3 ClosurePool::load_float3(Expr<std::uint32_t> slot,
                                std::uint32_t byte_offset) const noexcept {
  return make_float3(load_float(slot, byte_offset),
                     load_float(slot, byte_offset + 4u),
                     load_float(slot, byte_offset + 8u));
}

void ClosurePool::store_float3(Expr<std::uint32_t> slot,
                               std::uint32_t byte_offset,
                               Expr<luisa::float3> value) noexcept {
  store_float(slot, byte_offset, value.x);
  store_float(slot, byte_offset + 4u, value.y);
  store_float(slot, byte_offset + 8u, value.z);
}

UInt ClosurePool::load_spectral_valid(
    Expr<std::uint32_t> index) const noexcept {
  if (_ssa_mode()) {
    const auto capacity = static_cast<std::uint32_t>(_capacity);
    if (capacity <= 1u) {
      return _ssa_spectral_valid[0u];
    }
    if (const auto c = detail::try_const_uint(index)) {
      if (*c >= capacity) {
        return 0u;
      }
      return _ssa_spectral_valid[*c];
    }
    UInt result = 0u;
    for (std::uint32_t s = 0u; s < capacity; ++s) {
      result = select(result, _ssa_spectral_valid[s], index == s);
    }
    return result;
  }
  if (_capacity <= 1u) {
    return (*_spectral_weight_valid)[0u];
  }
  if (const auto c = detail::try_const_uint(index)) {
    if (*c >= _capacity) {
      return 0u;
    }
    return (*_spectral_weight_valid)[*c];
  }
  return (*_spectral_weight_valid)[index];
}

void ClosurePool::store_spectral_valid(Expr<std::uint32_t> index,
                                       Expr<std::uint32_t> value) noexcept {
  if (_ssa_mode()) {
    const auto capacity = static_cast<std::uint32_t>(_capacity);
    if (capacity <= 1u) {
      _ssa_spectral_valid[0u] = value;
      return;
    }
    if (const auto c = detail::try_const_uint(index)) {
      if (*c < capacity) {
        _ssa_spectral_valid[*c] = value;
      }
      return;
    }
    for (std::uint32_t s = 0u; s < capacity; ++s) {
      auto &dst = _ssa_spectral_valid[s];
      dst = select(dst, value, index == s);
    }
    return;
  }
  if (_capacity <= 1u) {
    (*_spectral_weight_valid)[0u] = value;
    return;
  }
  if (const auto c = detail::try_const_uint(index)) {
    if (*c < _capacity) {
      (*_spectral_weight_valid)[*c] = value;
    }
    return;
  }
  (*_spectral_weight_valid)[index] = value;
}

Float4 ClosurePool::load_spectral_chunk(
    Expr<std::uint32_t> index, std::uint32_t chunk) const noexcept {
  if (_ssa_mode()) {
    const auto capacity = static_cast<std::uint32_t>(_capacity);
    const auto slots = std::max(_capacity, std::size_t{1u});
    const auto base = static_cast<std::size_t>(chunk) * slots;
    if (capacity <= 1u) {
      return _ssa_spectral_chunks[base];
    }
    if (const auto c = detail::try_const_uint(index)) {
      if (*c >= capacity) {
        return make_float4(0.0f);
      }
      return _ssa_spectral_chunks[base + *c];
    }
    Float4 result = make_float4(0.0f);
    for (std::uint32_t s = 0u; s < capacity; ++s) {
      result =
          select(result, _ssa_spectral_chunks[base + s], index == s);
    }
    return result;
  }
  if (_capacity <= 1u) {
    return _spectral_weight_chunks[chunk][0u];
  }
  if (const auto c = detail::try_const_uint(index)) {
    if (*c >= _capacity) {
      return make_float4(0.0f);
    }
    return _spectral_weight_chunks[chunk][*c];
  }
  return _spectral_weight_chunks[chunk][index];
}

void ClosurePool::store_spectral_chunk(
    Expr<std::uint32_t> index, std::uint32_t chunk,
    Expr<luisa::float4> value) noexcept {
  if (_ssa_mode()) {
    const auto capacity = static_cast<std::uint32_t>(_capacity);
    const auto slots = std::max(_capacity, std::size_t{1u});
    const auto base = static_cast<std::size_t>(chunk) * slots;
    if (capacity <= 1u) {
      _ssa_spectral_chunks[base] = value;
      return;
    }
    if (const auto c = detail::try_const_uint(index)) {
      if (*c < capacity) {
        _ssa_spectral_chunks[base + *c] = value;
      }
      return;
    }
    for (std::uint32_t s = 0u; s < capacity; ++s) {
      auto &dst = _ssa_spectral_chunks[base + s];
      dst = select(dst, value, index == s);
    }
    return;
  }
  if (_capacity <= 1u) {
    _spectral_weight_chunks[chunk][0u] = value;
    return;
  }
  if (const auto c = detail::try_const_uint(index)) {
    if (*c < _capacity) {
      _spectral_weight_chunks[chunk][*c] = value;
    }
    return;
  }
  _spectral_weight_chunks[chunk][index] = value;
}

std::size_t ClosurePool::capacity() const noexcept { return _capacity; }

UInt ClosurePool::count() const noexcept { return _count; }

UInt ClosurePool::left() const noexcept { return _left; }

void ClosurePool::reset() noexcept {
  _count = 0u;
  _left = static_cast<std::uint32_t>(_capacity);
}

ClosurePool::Allocation
ClosurePool::allocate(Expr<std::uint32_t> closure_type,
                      Expr<luisa::float3> weight) noexcept {
  Allocation allocation{.index = _count, .valid = false};
  $if(_left != 0u) {
    static_assert(layout::ShaderClosure_weight == 0u &&
                  layout::ShaderClosure_type == 12u);
    store_vec4(allocation.index, 0u,
               make_uint4(weight.x.as<luisa::uint>(),
                          weight.y.as<luisa::uint>(),
                          weight.z.as<luisa::uint>(), closure_type));
    if (has_spectral_storage()) {
      store_spectral_valid(allocation.index, 0u);
    }
    // Native closure_alloc initializes only type/weight. Scattering setup
    // owns sample_weight/N; other closure kinds must not clobber those lanes.
    _count += 1u;
    _left -= 1u;
    allocation.valid = true;
  };
  return allocation;
}

void ClosurePool::set_spectral_weight(Expr<std::uint32_t> index,
                                      const SampledSpectrum &weight) noexcept {
  if (!has_spectral_storage()) {
    return;
  }
  const auto chunk_count = spectral_chunk_count();
  LUISA_ASSERT(weight.chunk_count() == chunk_count,
               "ClosurePool spectral chunk count mismatch.");
  const auto write_at = [&](Expr<std::uint32_t> slot_idx) noexcept {
    for (std::uint32_t c = 0u; c < chunk_count; ++c) {
      store_spectral_chunk(slot_idx, c, weight.chunk_at(c));
    }
    store_spectral_valid(slot_idx, 1u);
  };
  if (_capacity <= 1u) {
    write_at(0u);
    return;
  }
  if (const auto c = detail::try_const_uint(index)) {
    if (*c < _capacity) {
      write_at(*c);
    }
    return;
  }
  if (_ssa_mode()) {
    // SSA stores are branchless per-slot selects; out-of-range indices leave
    // every slot unchanged.
    write_at(index);
  } else {
    $if(index < static_cast<std::uint32_t>(_capacity)) {
      write_at(index);
    };
  }
}

Bool ClosurePool::has_spectral_weight(
    Expr<std::uint32_t> index) const noexcept {
  if (!has_spectral_storage()) {
    return false;
  }
  if (_capacity <= 1u) {
    return load_spectral_valid(0u) != 0u;
  }
  if (const auto c = detail::try_const_uint(index)) {
    if (*c >= _capacity) {
      return false;
    }
    return load_spectral_valid(*c) != 0u;
  }
  if (_ssa_mode()) {
    return load_spectral_valid(index) != 0u;
  }
  Bool result = false;
  $if(index < static_cast<std::uint32_t>(_capacity)) {
    result = (*_spectral_weight_valid)[index] != 0u;
  };
  return result;
}

SampledSpectrum ClosurePool::spectral_weight(
    Expr<std::uint32_t> index) const noexcept {
  if (!has_spectral_storage()) {
    return SampledSpectrum::zero(_options.spectral_dim);
  }
  const auto chunk_count = spectral_chunk_count();
  const auto from_chunks = [&](const luisa::vector<Float4> &vals) noexcept {
    if (_options.spectral_dim == 1u) {
      return SampledSpectrum::from_scalar(vals[0u].x);
    }
    if (_options.spectral_dim == 3u) {
      return SampledSpectrum::from_vec3(vals[0u].xyz());
    }
    if (_options.spectral_dim == 4u) {
      return SampledSpectrum::from_vec4(vals[0u]);
    }
    if (_options.spectral_dim == 8u) {
      return SampledSpectrum::from_vec8(vals[0u], vals[1u]);
    }
    return SampledSpectrum::from_chunks(_options.spectral_dim, vals);
  };
  if (_capacity <= 1u) {
    luisa::vector<Float4> vals;
    vals.reserve(chunk_count);
    for (std::uint32_t c = 0u; c < chunk_count; ++c) {
      vals.emplace_back(load_spectral_chunk(0u, c));
    }
    return from_chunks(vals);
  }
  if (const auto c = detail::try_const_uint(index)) {
    if (*c >= _capacity) {
      return SampledSpectrum::zero(_options.spectral_dim);
    }
    luisa::vector<Float4> vals;
    vals.reserve(chunk_count);
    for (std::uint32_t k = 0u; k < chunk_count; ++k) {
      vals.emplace_back(load_spectral_chunk(*c, k));
    }
    return from_chunks(vals);
  }
  if (_ssa_mode()) {
    // Out-of-range SSA indices fold to zero chunks, matching the zero-default
    // Local<T> path below.
    luisa::vector<Float4> vals;
    vals.reserve(chunk_count);
    for (std::uint32_t k = 0u; k < chunk_count; ++k) {
      vals.emplace_back(load_spectral_chunk(index, k));
    }
    return from_chunks(vals);
  }
  luisa::vector<Float4> vals;
  vals.reserve(chunk_count);
  for (std::uint32_t k = 0u; k < chunk_count; ++k) {
    vals.emplace_back(make_float4(0.0f));
  }
  $if(index < static_cast<std::uint32_t>(_capacity)) {
    for (std::uint32_t k = 0u; k < chunk_count; ++k) {
      vals[k] = _spectral_weight_chunks[k][index];
    }
  };
  return from_chunks(vals);
}

Bool ClosurePool::allocate_extra(const Allocation &owner,
                                 Expr<std::uint32_t> slot_count,
                                 ExtraPayload payload) noexcept {
  Bool allocated = false;
  $if(owner.valid) {
    $if(slot_count <= _left) {
      _left -= slot_count;
      if (payload == ExtraPayload::chiang_tints) {
        store_word(owner.index, chiang_tint_slot, _count + _left);
      } else if (payload == ExtraPayload::huang_hair) {
        store_word(owner.index, layout::HuangHairBSDF_extra, _count + _left);
      } else {
        static_assert(layout::MicrofacetBsdf_fresnel_type == 48u &&
                      layout::MicrofacetBsdf_fresnel == 56u);
        // Only word 2 of vec4[3] carries the tail slot index; words 1 & 3 are
        // padding, so a single scalar store avoids a 4-word read-modify-write.
        store_word(owner.index, layout::MicrofacetBsdf_fresnel, _count + _left);
      }
      allocated = true;
    }
    $else {
      /* closure_alloc_extra is called immediately after bsdf_alloc. The
       * owner identity makes that source precondition explicit and prevents
       * an unrelated closure from being removed by a malformed caller. */
      $if((_count != 0u) & (owner.index + 1u == _count)) {
        _count -= 1u;
        _left += 1u;
      };
    };
  };
  return allocated;
}

void ClosurePool::rollback_with_extra(
    const Allocation &owner, Expr<std::uint32_t> extra_slot_count) noexcept {
  $if(owner.valid & (_count != 0u) & (owner.index + 1u == _count)) {
    _count -= 1u;
    _left += 1u + extra_slot_count;
  };
}

void ClosurePool::set_type(Expr<std::uint32_t> index,
                           Expr<std::uint32_t> closure_type) noexcept {
  store_word(index, layout::ShaderClosure_type, closure_type);
}

void ClosurePool::set_weight(Expr<std::uint32_t> index,
                             Expr<luisa::float3> weight) noexcept {
  static_assert(layout::ShaderClosure_weight == 0u &&
                layout::ShaderClosure_type == 12u);
  store_float3(index, layout::ShaderClosure_weight, weight);
}

void ClosurePool::set_weight_and_type(
    Expr<std::uint32_t> index, Expr<luisa::float3> weight,
    Expr<std::uint32_t> closure_type) noexcept {
  static_assert(layout::ShaderClosure_weight == 0u &&
                layout::ShaderClosure_type == 12u);
  store_vec4(index, 0u,
             make_uint4(weight.x.as<luisa::uint>(),
                        weight.y.as<luisa::uint>(),
                        weight.z.as<luisa::uint>(), closure_type));
}

void ClosurePool::add_weight(Expr<std::uint32_t> index,
                             Expr<luisa::float3> weight) noexcept {
  static_assert(layout::ShaderClosure_weight == 0u &&
                layout::ShaderClosure_type == 12u);
  store_float3(index, layout::ShaderClosure_weight,
               load_float3(index, layout::ShaderClosure_weight) + weight);
}

void ClosurePool::set_sample_weight(Expr<std::uint32_t> index,
                                    Expr<float> sample_weight) noexcept {
  store_float(index, layout::ShaderClosure_sample_weight, sample_weight);
}

void ClosurePool::add_sample_weight(Expr<std::uint32_t> index,
                                    Expr<float> sample_weight) noexcept {
  static_assert(layout::ShaderClosure_sample_weight == 16u &&
                layout::ShaderClosure_N == 20u);
  store_float(index, layout::ShaderClosure_sample_weight,
              load_float(index, layout::ShaderClosure_sample_weight) +
                  sample_weight);
}

void ClosurePool::set_normal(Expr<std::uint32_t> index,
                             Expr<luisa::float3> normal) noexcept {
  static_assert(layout::ShaderClosure_sample_weight == 16u &&
                layout::ShaderClosure_N == 20u);
  store_float3(index, layout::ShaderClosure_N, normal);
}

void ClosurePool::set_sample_weight_and_normal(
    Expr<std::uint32_t> index, Expr<float> sample_weight,
    Expr<luisa::float3> normal) noexcept {
  static_assert(layout::ShaderClosure_sample_weight == 16u &&
                layout::ShaderClosure_N == 20u);
  store_vec4(index, 1u,
             make_uint4(sample_weight.as<luisa::uint>(),
                        normal.x.as<luisa::uint>(),
                        normal.y.as<luisa::uint>(),
                        normal.z.as<luisa::uint>()));
}

void ClosurePool::set_oren_nayar_param(Expr<std::uint32_t> index,
                                       const OrenNayarParam &param) noexcept {
  constexpr auto base = layout::OrenNayarBsdf_param;
  store_float(index, base + layout::OrenNayarParam_roughness, param.roughness);
  store_float(index, base + layout::OrenNayarParam_a, param.a);
  store_float(index, base + layout::OrenNayarParam_b, param.b);
  store_float3(index, base + layout::OrenNayarParam_multiscatter_term,
               param.multiscatter_term);
}

void ClosurePool::set_sheen_param(Expr<std::uint32_t> index,
                                  const SheenParam &param) noexcept {
  store_float(index, layout::SheenBsdf_roughness, param.roughness);
  store_float(index, layout::SheenBsdf_transformA, param.transform_a);
  store_float(index, layout::SheenBsdf_transformB, param.transform_b);
  store_float3(index, layout::SheenBsdf_T, param.T);
  store_float3(index, layout::SheenBsdf_B, param.B);
}

void ClosurePool::set_velvet_param(Expr<std::uint32_t> index,
                                   const VelvetParam &param) noexcept {
  store_float(index, layout::VelvetBsdf_sigma, param.sigma);
  store_float(index, layout::VelvetBsdf_invsigma2, param.invsigma2);
}

// The common header occupies the first two uint4 words. The relative
// measured-table offset fits in both full and compact closure slots.
static constexpr auto measured_table_word = 32u;
static_assert(cycles_closure::type_measured == CLOSURE_BSDF_MEASURED_ID);

void ClosurePool::set_measured(Expr<std::uint32_t> index, Expr<std::uint32_t> offset,
                               Expr<luisa::float3> tangent) noexcept {
  store_word(index, measured_table_word, offset);
  store_float3(index, measured_table_word + 4u, tangent);
}

MeasuredClosure ClosurePool::measured(Expr<std::uint32_t> index) const noexcept {
  return {.common = common(index),
          .table_offset = load_word(index, measured_table_word),
          .tangent = load_float3(index, measured_table_word + 4u)};
}

void ClosurePool::set_toon_param(Expr<std::uint32_t> index,
                                 const ToonParam &param) noexcept {
  store_float(index, layout::ToonBsdf_size, param.size);
  store_float(index, layout::ToonBsdf_smooth, param.smooth);
}

void ClosurePool::set_ray_portal_param(Expr<std::uint32_t> index,
                                       const RayPortalParam &param) noexcept {
  store_float3(index, layout::RayPortalClosure_P, param.P);
  store_float3(index, layout::RayPortalClosure_D, param.D);
}

void ClosurePool::set_hair_param(Expr<std::uint32_t> index,
                                 const HairParam &param) noexcept {
  store_float3(index, layout::HairBsdf_T, param.T);
  store_float(index, layout::HairBsdf_roughness1, param.roughness1);
  store_float(index, layout::HairBsdf_roughness2, param.roughness2);
  store_float(index, layout::HairBsdf_offset, param.offset);
}

void ClosurePool::set_chiang_hair_param(Expr<std::uint32_t> index,
                                        const ChiangHairParam &param) noexcept {
  store_float3(index, layout::ChiangHairBSDF_sigma, param.sigma);
  store_float(index, layout::ChiangHairBSDF_v, param.v);
  store_float(index, layout::ChiangHairBSDF_s, param.s);
  store_float(index, layout::ChiangHairBSDF_alpha, param.alpha);
  store_float(index, layout::ChiangHairBSDF_eta, param.eta);
  store_float(index, layout::ChiangHairBSDF_m0_roughness, param.m0_roughness);
  store_float(index, layout::ChiangHairBSDF_h, param.h);
  store_word(index, chiang_tint_slot, param.tint_slot);
}

void ClosurePool::set_chiang_hair_tints(Expr<std::uint32_t> index,
                                        const ChiangHairTints &tints) noexcept {
  const auto slot = load_word(index, chiang_tint_slot);
  store_float3(slot, 0u, tints.reflection);
  store_float3(slot, 16u, tints.transmission);
  store_float3(slot, 32u, tints.secondary);
}

void ClosurePool::set_huang_hair(Expr<std::uint32_t> index,
                                 const HuangHairParam &param,
                                 const HuangHairExtra &extra) noexcept {
  store_float3(index, layout::HuangHairBSDF_sigma, param.sigma);
  store_float(index, layout::HuangHairBSDF_roughness, param.roughness);
  store_float(index, layout::HuangHairBSDF_tilt, param.tilt);
  store_float(index, layout::HuangHairBSDF_eta, param.eta);
  store_float(index, layout::HuangHairBSDF_aspect_ratio, param.aspect_ratio);
  store_float(index, layout::HuangHairBSDF_h, param.h);
  const auto tail = load_word(index, layout::HuangHairBSDF_extra);
  store_float(tail, layout::HuangHairExtra_R, extra.R);
  store_float(tail, layout::HuangHairExtra_TT, extra.TT);
  store_float(tail, layout::HuangHairExtra_TRT, extra.TRT);
  store_float3(tail, layout::HuangHairExtra_Y, extra.Y);
  store_float3(tail, layout::HuangHairExtra_Z, extra.Z);
  store_float3(tail, layout::HuangHairExtra_wi, extra.wi);
  store_float(tail, layout::HuangHairExtra_radius, extra.radius);
  store_float(tail, layout::HuangHairExtra_e2, extra.e2);
  store_float(tail, layout::HuangHairExtra_pixel_coverage,
              extra.pixel_coverage);
}

void ClosurePool::set_bssrdf_param(Expr<std::uint32_t> index,
                                   const BssrdfParam &param) noexcept {
  store_float3(index, layout::Bssrdf_radius, param.radius);
  store_float3(index, layout::Bssrdf_albedo, param.albedo);
  store_float(index, layout::Bssrdf_anisotropy, param.anisotropy);
  store_float(index, layout::Bssrdf_ior, param.ior);
  store_float(index, layout::Bssrdf_alpha, param.alpha);
}

// The first padding word after fresnel_type is available even in 64-byte
// compact slots. Keep the tag and the optional Fresnel tail index intact.
static constexpr auto sheet_scatter_offset = layout::MicrofacetBsdf_fresnel_type + 4u;
static_assert(sheet_scatter_offset == 52u &&
              sheet_scatter_offset + 4u <= layout::MicrofacetBsdf_fresnel);

void ClosurePool::set_thin_glass_scatter(Expr<std::uint32_t> index,
                                         Expr<float> albedo) noexcept {
  store_float(index, sheet_scatter_offset, albedo);
}

Float ClosurePool::thin_glass_scatter(Expr<std::uint32_t> index) const noexcept {
  return load_float(index, sheet_scatter_offset);
}

void ClosurePool::set_microfacet_param(Expr<std::uint32_t> index,
                                       const MicrofacetParam &param) noexcept {
  static_assert(layout::MicrofacetBsdf_alpha_x == 32u &&
                layout::MicrofacetBsdf_alpha_y == 36u &&
                layout::MicrofacetBsdf_ior == 40u &&
                layout::MicrofacetBsdf_energy_scale == 44u &&
                layout::MicrofacetBsdf_fresnel_type == 48u &&
                layout::MicrofacetBsdf_fresnel == 56u &&
                layout::MicrofacetBsdf_T == 64u);
  store_vec4(index, 2u,
             make_uint4(param.alpha_x.as<luisa::uint>(),
                        param.alpha_y.as<luisa::uint>(),
                        param.ior.as<luisa::uint>(),
                        param.energy_scale.as<luisa::uint>()));
  if (_options.may_have_extra_fresnel) {
    // Only word 0 carries fresnel_type; word 2 holds the tail slot written by
    // allocate_extra() and words 1/3 are unread padding.
    store_word(index, layout::MicrofacetBsdf_fresnel_type, param.fresnel_type);
  } else {
    store_word(index, layout::MicrofacetBsdf_fresnel_type, param.fresnel_type);
  }
  if (_options.may_have_anisotropic_microfacet) {
    store_vec4(index, 4u,
               make_uint4(param.T.x.as<luisa::uint>(),
                          param.T.y.as<luisa::uint>(),
                          param.T.z.as<luisa::uint>(), 0u));
  }
}

void ClosurePool::blur_microfacet_roughness(Expr<std::uint32_t> index,
                                            Expr<float> roughness) noexcept {
  static_assert(layout::MicrofacetBsdf_alpha_x == 32u &&
                layout::MicrofacetBsdf_alpha_y == 36u);
  const auto v2 = load_vec4(index, 2u);
  const auto alpha_x = max(roughness, v2.x.as<float>());
  const auto alpha_y = max(roughness, v2.y.as<float>());
  store_vec4(index, 2u,
             make_uint4(alpha_x.as<luisa::uint>(), alpha_y.as<luisa::uint>(),
                        v2.z, v2.w));
}

void ClosurePool::set_generalized_schlick(
    Expr<std::uint32_t> index,
    const FresnelGeneralizedSchlick &fresnel) noexcept {
  const auto tail = load_word(index, layout::MicrofacetBsdf_fresnel);
  static_assert(layout::FresnelGeneralizedSchlick_f0 == 32u &&
                layout::FresnelGeneralizedSchlick_f90 == 44u &&
                layout::FresnelGeneralizedSchlick_exponent == 56u);
  if (!_options.may_have_thin_film &&
      !_options.may_have_custom_generalized_schlick &&
      !_options.may_have_positive_exponent) {
    store_vec4(tail, 2u,
               make_uint4(fresnel.f0.x.as<luisa::uint>(),
                          fresnel.f0.y.as<luisa::uint>(),
                          fresnel.f0.z.as<luisa::uint>(), 0u));
    return;
  }
  constexpr auto film = layout::FresnelGeneralizedSchlick_thin_film;
  if (_options.may_have_thin_film) {
    store_float(tail, film + layout::FresnelThinFilm_thickness,
                fresnel.thin_film.thickness);
    store_float(tail, film + layout::FresnelThinFilm_ior, fresnel.thin_film.ior);
  }
  if (_options.may_have_custom_generalized_schlick) {
    store_float3(tail, layout::FresnelGeneralizedSchlick_reflection_tint,
                 fresnel.reflection_tint);
    store_float3(tail, layout::FresnelGeneralizedSchlick_transmission_tint,
                 fresnel.transmission_tint);
  }
  store_vec4(tail, 2u,
             make_uint4(fresnel.f0.x.as<luisa::uint>(),
                        fresnel.f0.y.as<luisa::uint>(),
                        fresnel.f0.z.as<luisa::uint>(),
                        fresnel.f90.x.as<luisa::uint>()));
  if (_options.may_have_positive_exponent ||
      _options.may_have_custom_generalized_schlick) {
    store_vec4(tail, 3u,
               make_uint4(fresnel.f90.y.as<luisa::uint>(),
                          fresnel.f90.z.as<luisa::uint>(),
                          fresnel.exponent.as<luisa::uint>(), 0u));
  }
}

void ClosurePool::set_fresnel_conductor(
    Expr<std::uint32_t> index, const FresnelConductor &fresnel) noexcept {
  const auto tail = load_word(index, layout::MicrofacetBsdf_fresnel);
  constexpr auto film = layout::FresnelConductor_thin_film;
  if (_options.may_have_thin_film) {
    store_float(tail, film + layout::FresnelThinFilm_thickness,
                fresnel.thin_film.thickness);
    store_float(tail, film + layout::FresnelThinFilm_ior, fresnel.thin_film.ior);
  }
  store_float3(tail, layout::FresnelConductor_ior + layout::complex_Spectrum_re,
               fresnel.ior);
  store_float3(tail, layout::FresnelConductor_ior + layout::complex_Spectrum_im,
               fresnel.extinction);
}

void ClosurePool::set_fresnel_f82_tint(Expr<std::uint32_t> index,
                                       const FresnelF82Tint &fresnel) noexcept {
  const auto tail = load_word(index, layout::MicrofacetBsdf_fresnel);
  constexpr auto film = layout::FresnelF82Tint_thin_film;
  if (_options.may_have_thin_film) {
    store_float(tail, film + layout::FresnelThinFilm_thickness,
                fresnel.thin_film.thickness);
    store_float(tail, film + layout::FresnelThinFilm_ior, fresnel.thin_film.ior);
  }
  store_float3(tail, layout::FresnelF82Tint_f0, fresnel.f0);
  store_float3(tail, layout::FresnelF82Tint_b, fresnel.b);
}

void ClosurePool::set_left(Expr<std::uint32_t> left) noexcept { _left = left; }

UInt ClosurePool::closure_type(Expr<std::uint32_t> index) const noexcept {
  return load_word(index, layout::ShaderClosure_type);
}

Float ClosurePool::closure_sample_weight(
    Expr<std::uint32_t> index) const noexcept {
  return load_float(index, layout::ShaderClosure_sample_weight);
}

ShaderClosureCommon
ClosurePool::common(Expr<std::uint32_t> index) const noexcept {
  static_assert(layout::ShaderClosure_weight == 0u &&
                layout::ShaderClosure_type == 12u &&
                layout::ShaderClosure_sample_weight == 16u &&
                layout::ShaderClosure_N == 20u);
  const auto v0 = load_vec4(index, 0u);
  const auto v1 = load_vec4(index, 1u);
  return {.weight = make_float3(v0.x.as<float>(), v0.y.as<float>(),
                                v0.z.as<float>()),
          .type = v0.w,
          .sample_weight = v1.x.as<float>(),
          .N = make_float3(v1.y.as<float>(), v1.z.as<float>(),
                           v1.w.as<float>())};
}

OrenNayarClosure
ClosurePool::oren_nayar(Expr<std::uint32_t> index) const noexcept {
  constexpr auto base = layout::OrenNayarBsdf_param;
  return {
      .common = common(index),
      .param = {.roughness =
                    load_float(index, base + layout::OrenNayarParam_roughness),
                .a = load_float(index, base + layout::OrenNayarParam_a),
                .b = load_float(index, base + layout::OrenNayarParam_b),
                .multiscatter_term = load_float3(
                    index, base + layout::OrenNayarParam_multiscatter_term)}};
}

SheenClosure ClosurePool::sheen(Expr<std::uint32_t> index) const noexcept {
  return {
      .common = common(index),
      .param = {.roughness = load_float(index, layout::SheenBsdf_roughness),
                .transform_a = load_float(index, layout::SheenBsdf_transformA),
                .transform_b = load_float(index, layout::SheenBsdf_transformB),
                .T = load_float3(index, layout::SheenBsdf_T),
                .B = load_float3(index, layout::SheenBsdf_B)}};
}

VelvetClosure ClosurePool::velvet(Expr<std::uint32_t> index) const noexcept {
  return {
      .common = common(index),
      .param = {.sigma = load_float(index, layout::VelvetBsdf_sigma),
                .invsigma2 = load_float(index, layout::VelvetBsdf_invsigma2)}};
}

ToonClosure ClosurePool::toon(Expr<std::uint32_t> index) const noexcept {
  return {.common = common(index),
          .param = {.size = load_float(index, layout::ToonBsdf_size),
                    .smooth = load_float(index, layout::ToonBsdf_smooth)}};
}

RayPortalClosure
ClosurePool::ray_portal(Expr<std::uint32_t> index) const noexcept {
  return {.common = common(index),
          .param = {.P = load_float3(index, layout::RayPortalClosure_P),
                    .D = load_float3(index, layout::RayPortalClosure_D)}};
}

HairClosure ClosurePool::hair(Expr<std::uint32_t> index) const noexcept {
  return {
      .common = common(index),
      .param = {.T = load_float3(index, layout::HairBsdf_T),
                .roughness1 = load_float(index, layout::HairBsdf_roughness1),
                .roughness2 = load_float(index, layout::HairBsdf_roughness2),
                .offset = load_float(index, layout::HairBsdf_offset)}};
}

ChiangHairClosure
ClosurePool::chiang_hair(Expr<std::uint32_t> index) const noexcept {
  const auto slot = load_word(index, chiang_tint_slot);
  ChiangHairTints tints{make_float3(1.f), make_float3(1.f), make_float3(1.f)};
  $if(slot != 0u) {
    tints.reflection = load_float3(slot, 0u);
    tints.transmission = load_float3(slot, 16u);
    tints.secondary = load_float3(slot, 32u);
  };
  return {.common = common(index),
          .param = {.sigma = load_float3(index, layout::ChiangHairBSDF_sigma),
                    .v = load_float(index, layout::ChiangHairBSDF_v),
                    .s = load_float(index, layout::ChiangHairBSDF_s),
                    .alpha = load_float(index, layout::ChiangHairBSDF_alpha),
                    .eta = load_float(index, layout::ChiangHairBSDF_eta),
                    .m0_roughness =
                        load_float(index, layout::ChiangHairBSDF_m0_roughness),
                    .h = load_float(index, layout::ChiangHairBSDF_h),
                    .tint_slot = slot},
          .tints = tints};
}

HuangHairClosure
ClosurePool::huang_hair(Expr<std::uint32_t> index) const noexcept {
  const auto tail = load_word(index, layout::HuangHairBSDF_extra);
  return {
      .common = common(index),
      .param = {.sigma = load_float3(index, layout::HuangHairBSDF_sigma),
                .roughness = load_float(index, layout::HuangHairBSDF_roughness),
                .tilt = load_float(index, layout::HuangHairBSDF_tilt),
                .eta = load_float(index, layout::HuangHairBSDF_eta),
                .aspect_ratio =
                    load_float(index, layout::HuangHairBSDF_aspect_ratio),
                .h = load_float(index, layout::HuangHairBSDF_h)},
      .extra = {.R = load_float(tail, layout::HuangHairExtra_R),
                .TT = load_float(tail, layout::HuangHairExtra_TT),
                .TRT = load_float(tail, layout::HuangHairExtra_TRT),
                .Y = load_float3(tail, layout::HuangHairExtra_Y),
                .Z = load_float3(tail, layout::HuangHairExtra_Z),
                .wi = load_float3(tail, layout::HuangHairExtra_wi),
                .radius = load_float(tail, layout::HuangHairExtra_radius),
                .e2 = load_float(tail, layout::HuangHairExtra_e2),
                .pixel_coverage =
                    load_float(tail, layout::HuangHairExtra_pixel_coverage)}};
}

BssrdfClosure ClosurePool::bssrdf(Expr<std::uint32_t> index) const noexcept {
  return {.common = common(index),
          .param = {.radius = load_float3(index, layout::Bssrdf_radius),
                    .albedo = load_float3(index, layout::Bssrdf_albedo),
                    .anisotropy = load_float(index, layout::Bssrdf_anisotropy),
                    .ior = load_float(index, layout::Bssrdf_ior),
                    .alpha = load_float(index, layout::Bssrdf_alpha)}};
}

MicrofacetClosure
ClosurePool::microfacet(Expr<std::uint32_t> index) const noexcept {
  /* Do not eagerly project the discriminated extra payload. Cycles stores a
   * pointer here and dereferences it only after testing fresnel_type. The
   * storage handle keeps that branch-local lifetime in the generated DSL. */
  return {.common = common(index),
          .param = microfacet_param(index),
          .generalized_schlick = {.thin_film = {.thickness = 0.0f, .ior = 0.0f},
                                  .reflection_tint = make_float3(0.0f),
                                  .transmission_tint = make_float3(0.0f),
                                  .f0 = make_float3(0.0f),
                                  .f90 = make_float3(0.0f),
                                  .exponent = 0.0f},
          .storage = this,
          .storage_index = index};
}

FresnelGeneralizedSchlick
ClosurePool::generalized_schlick(Expr<std::uint32_t> index) const noexcept {
  const auto tail = load_word(index, layout::MicrofacetBsdf_fresnel);
  const auto v2 = load_vec4(tail, 2u);
  const auto f0 = make_float3(v2.x.as<float>(), v2.y.as<float>(),
                              v2.z.as<float>());
  if (!_options.may_have_thin_film &&
      !_options.may_have_custom_generalized_schlick &&
      !_options.may_have_positive_exponent) {
    return {.thin_film = {.thickness = 0.0f, .ior = 0.0f},
            .reflection_tint = make_float3(1.0f),
            .transmission_tint = make_float3(0.0f),
            .f0 = f0,
            .f90 = make_float3(1.0f),
            .exponent = -1.0f};
  }
  constexpr auto film = layout::FresnelGeneralizedSchlick_thin_film;
  FresnelThinFilm tf{.thickness = 0.0f, .ior = 0.0f};
  if (_options.may_have_thin_film) {
    tf.thickness = load_float(tail, film + layout::FresnelThinFilm_thickness);
    tf.ior = load_float(tail, film + layout::FresnelThinFilm_ior);
  }
  Float3 refl_tint = make_float3(1.0f);
  Float3 trans_tint = make_float3(0.0f);
  if (_options.may_have_custom_generalized_schlick) {
    refl_tint =
        load_float3(tail, layout::FresnelGeneralizedSchlick_reflection_tint);
    trans_tint =
        load_float3(tail, layout::FresnelGeneralizedSchlick_transmission_tint);
  }
  Float3 f90 = make_float3(1.0f);
  Float exponent = -1.0f;
  if (_options.may_have_positive_exponent ||
      _options.may_have_custom_generalized_schlick) {
    const auto v3 = load_vec4(tail, 3u);
    f90 = make_float3(v2.w.as<float>(), v3.x.as<float>(), v3.y.as<float>());
    exponent = v3.z.as<float>();
  }
  return {.thin_film = tf,
          .reflection_tint = refl_tint,
          .transmission_tint = trans_tint,
          .f0 = f0,
          .f90 = f90,
          .exponent = exponent};
}

MicrofacetConductorClosure
ClosurePool::microfacet_conductor(Expr<std::uint32_t> index) const noexcept {
  const auto tail = load_word(index, layout::MicrofacetBsdf_fresnel);
  constexpr auto film = layout::FresnelConductor_thin_film;
  FresnelThinFilm tf{.thickness = 0.0f, .ior = 0.0f};
  if (_options.may_have_thin_film) {
    tf.thickness = load_float(tail, film + layout::FresnelThinFilm_thickness);
    tf.ior = load_float(tail, film + layout::FresnelThinFilm_ior);
  }
  return {
      .common = common(index),
      .param = microfacet_param(index),
      .conductor = {
          .thin_film = tf,
          .ior = load_float3(tail, layout::FresnelConductor_ior +
                                       layout::complex_Spectrum_re),
          .extinction = load_float3(tail, layout::FresnelConductor_ior +
                                              layout::complex_Spectrum_im)}};
}

MicrofacetF82TintClosure
ClosurePool::microfacet_f82_tint(Expr<std::uint32_t> index) const noexcept {
  const auto tail = load_word(index, layout::MicrofacetBsdf_fresnel);
  constexpr auto film = layout::FresnelF82Tint_thin_film;
  FresnelThinFilm tf{.thickness = 0.0f, .ior = 0.0f};
  if (_options.may_have_thin_film) {
    tf.thickness = load_float(tail, film + layout::FresnelThinFilm_thickness);
    tf.ior = load_float(tail, film + layout::FresnelThinFilm_ior);
  }
  return {.common = common(index),
          .param = microfacet_param(index),
          .f82_tint = {
              .thin_film = tf,
              .f0 = load_float3(tail, layout::FresnelF82Tint_f0),
              .b = load_float3(tail, layout::FresnelF82Tint_b)}};
}

MicrofacetParam
ClosurePool::microfacet_param(Expr<std::uint32_t> index) const noexcept {
  const auto v2 = load_vec4(index, 2u);
  Float3 tangent = make_float3(0.0f);
  if (_options.may_have_anisotropic_microfacet) {
    const auto v4 = load_vec4(index, 4u);
    tangent = make_float3(v4.x.as<float>(), v4.y.as<float>(), v4.z.as<float>());
  }
  return {.alpha_x = v2.x.as<float>(),
          .alpha_y = v2.y.as<float>(),
          .ior = v2.z.as<float>(),
          .energy_scale = v2.w.as<float>(),
          .fresnel_type = load_word(index, layout::MicrofacetBsdf_fresnel_type),
          .T = tangent};
}

} // namespace psycles::luisa_backend::cycles_svm
