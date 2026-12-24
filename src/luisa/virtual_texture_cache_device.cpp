#include "virtual_texture_cache.h"
#include "../render/schedule/memory/vt/cache_detail.h"

#include "cycles_texture_sampling.h"
#include "../render/schedule/memory/vt/cache_lod.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>

#include <luisa/dsl/builtin.h>
#include <luisa/dsl/sugar.h>

namespace psycles::luisa_backend::detail {
namespace {

using namespace luisa::compute;

// Warp-coalesced global atomic fetch_add: active lanes hitting the same key
// merge their weights into one atomic. Coherent warps take the equal-key fast
// path; otherwise up to four distinct keys per warp are peeled and aggregated
// before any remaining lanes fall back to individual atomics. Callers pass the
// host-computed warp size so scalar (CPU) devices never execute warp ops.
void emit_warp_aggregated_fetch_add(
    const Expr<Buffer<luisa::uint>> &buffer,
    const Expr<luisa::uint> &key,
    const Expr<luisa::uint> &weight,
    std::uint32_t warp_size) noexcept {
  if (warp_size <= 1u) {
    static_cast<void>(buffer.atomic(key).fetch_add(weight));
    return;
  }
  $if (warp_active_all_equal(key)) {
    const auto total = warp_active_sum(weight);
    $if (warp_is_first_active_lane()) {
      static_cast<void>(buffer.atomic(key).fetch_add(total));
    };
  } $else {
    Bool remaining = true;
    for (std::uint32_t round = 0u; round < 4u; ++round) {
      $if (remaining) {
        const auto peer_key = warp_read_first_active_lane(key);
        const auto match = key == peer_key;
        const auto group_total = warp_active_sum(
            select(def(0u), weight, match));
        $if (match & warp_is_first_active_lane()) {
          static_cast<void>(buffer.atomic(peer_key).fetch_add(group_total));
        };
        remaining = remaining & (!match);
      };
    }
    $if (remaining) {
      static_cast<void>(buffer.atomic(key).fetch_add(weight));
    };
  };
}

// Warp-coalesced global atomic fetch_or for the miss bitset. Same 2-level
// aggregation scheme as emit_warp_aggregated_fetch_add.
void emit_warp_aggregated_fetch_or(
    const BufferUInt &buffer,
    const Expr<luisa::uint> &key,
    const Expr<luisa::uint> &value,
    std::uint32_t warp_size) noexcept {
  if (warp_size <= 1u) {
    static_cast<void>(buffer.atomic(key).fetch_or(value));
    return;
  }
  $if (warp_active_all_equal(key)) {
    const auto merged = warp_active_bit_or(value);
    $if (warp_is_first_active_lane()) {
      static_cast<void>(buffer.atomic(key).fetch_or(merged));
    };
  } $else {
    Bool remaining = true;
    for (std::uint32_t round = 0u; round < 4u; ++round) {
      $if (remaining) {
        const auto peer_key = warp_read_first_active_lane(key);
        const auto match = key == peer_key;
        const auto merged =
            warp_active_bit_or(select(def(0u), value, match));
        $if (match & warp_is_first_active_lane()) {
          static_cast<void>(buffer.atomic(peer_key).fetch_or(merged));
        };
        remaining = remaining & (!match);
      };
    }
    $if (remaining) {
      static_cast<void>(buffer.atomic(key).fetch_or(value));
    };
  };
}

void emit_vt_stamp_slot_epoch(
    const Var<VtPoolConfigGpu> &cfg,
    const BufferUInt &slot_epoch,
    const BufferUInt &current_epoch,
    const UInt &pool_idx,
    const UInt &entry) noexcept {
  const auto slot = entry & vt_page_slot_mask;
  const auto epoch = current_epoch.read(pool_idx);
  $if(epoch != 0u) {
    const auto epoch_idx = cfg.epoch_offset + slot;
    $if(slot_epoch.read(epoch_idx) != epoch) {
      slot_epoch.write(epoch_idx, epoch);
    };
  };
}

void emit_vt_pool_hit_coords(
    const Var<VtPoolConfigGpu> &cfg,
    const BufferUInt &slot_epoch,
    const BufferUInt &current_epoch,
    const UInt &pool_idx,
    const UInt &entry,
    std::uint32_t physical_tile_size,
    Float &ox_f,
    Float &oy_f,
    UInt &bindless_base,
    Float &inv_w,
    Float &inv_h,
    bool stamp_epoch = true) noexcept {
  const auto slot = entry & vt_page_slot_mask;
  if (stamp_epoch) {
    emit_vt_stamp_slot_epoch(cfg, slot_epoch, current_epoch, pool_idx, entry);
  }
  const auto atlas_idx = slot >> cfg.slots_per_atlas_log2;
  const auto slot_in_atlas = slot & cfg.slots_per_atlas_mask;
  inv_w = cfg.full_inv_w;
  inv_h = ite(atlas_idx + 1u == cfg.num_atlases, cfg.last_inv_h,
              cfg.full_inv_h);
  const auto slot_tx = slot_in_atlas & cfg.atlas_tiles_x_mask;
  const auto slot_ty = slot_in_atlas >> cfg.atlas_tiles_x_log2;
  ox_f = cast<float>(slot_tx * physical_tile_size);
  oy_f = cast<float>(slot_ty * physical_tile_size);
  bindless_base = cfg.bindless_base + (atlas_idx << 1u);
}

[[nodiscard]] Float4 apply_vt_pool_swizzle(
    const Float4 &c,
    const UInt &swizzle) noexcept {
  Float4 out = c;
  $if(swizzle == static_cast<luisa::uint>(VtChannelSwizzle::rrr1)) {
    out = make_float4(c.x, c.x, c.x, 1.0f);
  } $elif(swizzle == static_cast<luisa::uint>(VtChannelSwizzle::rrrg)) {
    out = make_float4(c.x, c.x, c.x, c.y);
  };
  return out;
}

// Filtering inside one page commutes with this affine transform, but
// adjacent mip levels can have completely different scales and offsets.
// Reconstruct before combining those levels. No extra binding or generated
// code is needed for scenes without range-compressed images.
[[nodiscard]] Float4 decode_vt_sample(
    const Float4 &raw, const UInt &swizzle, bool has_ranges, const UInt &base,
    const UInt &entry, const BufferUInt &table) noexcept {
  Float4 value = apply_vt_pool_swizzle(raw, swizzle);
  if (has_ranges) {
    $if(base != 0u) {
      const auto idx = base + (entry & vt_page_slot_mask) * vt_range_words;
      auto read4 = [&](luisa::uint n) {
        return make_float4(table.read(idx + n).as<float>(),
                           table.read(idx + n + 1u).as<float>(),
                           table.read(idx + n + 2u).as<float>(),
                           table.read(idx + n + 3u).as<float>());
      };
      value = read4(0u) + value * read4(4u);
    };
  }
  return value;
}

[[nodiscard]] Float4 emit_vt_sample_linear(
    const BindlessVar &atlas_heap,
    const UInt &bindless_base,
    const Float &ox_f,
    const Float &oy_f,
    const Float &tex_x,
    const Float &tex_y,
    const UInt &tile_origin_x,
    const UInt &tile_origin_y,
    const UInt &valid_w,
    const UInt &valid_h,
    std::uint32_t tile_border) noexcept {
  // Resolve the interpolation weights in image space, before adding
  // either the page border or the physical slot. Even a small translation
  // can move a value across a sampler rounding threshold.
  const auto pixel = make_float2(tex_x, tex_y) - 0.5f;
  const auto lower = floor(pixel);
  const auto frac = pixel - lower;
  const auto local = lower - make_float2(cast<float>(tile_origin_x), cast<float>(tile_origin_y)) +
                     static_cast<float>(tile_border);
  const auto last = make_float2(make_uint2(valid_w, valid_h) + 2u * tile_border - 1u);
  const auto lo = make_uint2(clamp(local, make_float2(0.f), last));
  const auto hi = make_uint2(clamp(local + 1.f, make_float2(0.f), last));
  // A two-by-two ramp uses the same native fraction rounding as an
  // ordinary texture, including samplers with discrete subtexel precision.
  const auto t = atlas_heap.tex2d(vt_linear_weights_slot).sample(frac * 0.5f + 0.25f);
  const auto base = make_uint2(cast<uint>(ox_f), cast<uint>(oy_f));
  auto tile = atlas_heap.tex2d(bindless_base);
  const auto c00 = tile.read(base + lo);
  const auto c10 = tile.read(base + make_uint2(hi.x, lo.y));
  const auto c01 = tile.read(base + make_uint2(lo.x, hi.y));
  const auto c11 = tile.read(base + hi);
  return lerp(lerp(c00, c10, t.x), lerp(c01, c11, t.x), t.y);
}

void emit_vt_record_miss_bitset(const BufferUInt &miss_bitset,
                                 const UInt &page_id,
                                 std::uint32_t warp_size) noexcept {
  const auto word = page_id >> 5u;
  const auto bit = 1u << (page_id & 31u);
  $if((miss_bitset.read(word) & bit) == 0u) {
    emit_warp_aggregated_fetch_or(miss_bitset, word, bit, warp_size);
  };
}

} // namespace

VirtualTextureCache::Impl::SampleCallable
VirtualTextureCache::Impl::record_linear_repeat_sampler(
    std::uint32_t physical_tile_size,
    std::uint32_t tile_border,
    std::uint32_t logical_tile_size,
    bool has_ranges,
    luisa::string_view name,
    std::uint32_t warp_size) noexcept {
  VirtualTextureCache::Impl::SampleCallable fn{
      [physical_tile_size, tile_border, logical_tile_size, has_ranges,
       warp_size](
          BufferVar<VtPoolConfigGpu> pool_cfgs,
          BufferVar<VtImageDescGpu> descs,
          BufferUInt page_table,
          BufferUInt slot_epoch,
          BufferUInt current_epoch,
          BufferUInt miss_bitset,
          BindlessVar atlas_heap,
          UInt pool_idx,
          UInt binding_id,
          Float2 uv) noexcept {
        Var<VtSampleResult> out;
        out.color = make_float4(0.0f);
        out.miss_page = vt_invalid_page;
        const auto cfg = pool_cfgs.read(pool_idx);
        $if(cfg.num_atlases == 0u) {
          out.color = make_float4(1.0f, 0.0f, 1.0f, 1.0f);
        } $else {
          const auto desc = descs.read(binding_id);
          const auto w_u = desc.width;
          const auto h_u = desc.height;
          const auto fx = uv.x - floor(uv.x);
          const auto fy = uv.y - floor(uv.y);
          const auto safe_fx = ite((fx >= 0.0f) & (fx < 1.0f), fx, 0.0f);
          const auto safe_fy = ite((fy >= 0.0f) & (fy < 1.0f), fy, 0.0f);
          const auto tex_x = safe_fx * cast<float>(w_u);
          const auto tex_y = safe_fy * cast<float>(h_u);
          const auto ix = clamp(cast<int>(floor(tex_x)), 0, cast<int>(w_u) - 1);
          const auto iy = clamp(cast<int>(floor(tex_y)), 0, cast<int>(h_u) - 1);
          const auto T = UInt(logical_tile_size);
          const auto tx = cast<uint>(ix) / T;
          const auto ty = cast<uint>(iy) / T;
          const auto page_id = desc.page_table_offset + ty * desc.tiles_x + tx;
          const auto entry = page_table.read(page_id);
          $if((entry & vt_page_resident_bit) != 0u) {
            Float ox_f;
            Float oy_f;
            UInt bindless_base;
            Float inv_w;
            Float inv_h;
            emit_vt_pool_hit_coords(
                cfg, slot_epoch, current_epoch, pool_idx, entry,
                physical_tile_size, ox_f, oy_f, bindless_base, inv_w, inv_h);
            const auto tile_origin_x = tx * T;
            const auto tile_origin_y = ty * T;
            out.color = decode_vt_sample(
                emit_vt_sample_linear(
                    atlas_heap, bindless_base, ox_f, oy_f,
                    tex_x, tex_y, tile_origin_x, tile_origin_y,
                    min(T, w_u - tile_origin_x), min(T, h_u - tile_origin_y), tile_border),
                cfg.channel_swizzle, has_ranges, desc.decode_offset, entry, page_table);
          } $else {
            out.miss_page = page_id;
            emit_vt_record_miss_bitset(miss_bitset, page_id, warp_size);
          };
        };
        return out;
      }};
  fn.set_name(name);
  return fn;
}

VirtualTextureCache::Impl::SampleCallable
VirtualTextureCache::Impl::record_linear_any_ext_sampler(
    std::uint32_t physical_tile_size,
    std::uint32_t tile_border,
    std::uint32_t logical_tile_size,
    bool has_ranges,
    luisa::string_view name,
    std::uint32_t warp_size) noexcept {
  VirtualTextureCache::Impl::SampleCallable fn{
      [physical_tile_size, tile_border, logical_tile_size, has_ranges,
       warp_size](
          BufferVar<VtPoolConfigGpu> pool_cfgs,
          BufferVar<VtImageDescGpu> descs,
          BufferUInt page_table,
          BufferUInt slot_epoch,
          BufferUInt current_epoch,
          BufferUInt miss_bitset,
          BindlessVar atlas_heap,
          UInt pool_idx,
          UInt binding_id,
          Float2 uv) noexcept {
        Var<VtSampleResult> out;
        out.color = make_float4(0.0f);
        out.miss_page = vt_invalid_page;
        const auto cfg = pool_cfgs.read(pool_idx);
        $if(cfg.num_atlases == 0u) {
          out.color = make_float4(1.0f, 0.0f, 1.0f, 1.0f);
        } $else {
          const auto desc = descs.read(binding_id);
          const auto w_u = desc.width;
          const auto h_u = desc.height;
          const auto w_f = cast<float>(w_u);
          const auto h_f = cast<float>(h_u);
          const auto tx_count = desc.tiles_x;
          const auto ty_count = desc.tiles_y;
          const auto pt_offset = desc.page_table_offset;
          const auto dyn_ext =
              (desc.flags & vt_desc_ext_mask) >> vt_desc_ext_shift;

          Bool clipped_out = def(false);
          const auto tex_x =
              vt_wrap_axis(uv.x, w_f, dyn_ext, nullptr, clipped_out);
          const auto tex_y =
              vt_wrap_axis(uv.y, h_f, dyn_ext, nullptr, clipped_out);

          $if(!clipped_out) {
            const auto ix = clamp(cast<int>(floor(tex_x)), 0, cast<int>(w_u) - 1);
            const auto iy = clamp(cast<int>(floor(tex_y)), 0, cast<int>(h_u) - 1);
            const auto T = UInt(logical_tile_size);
            const auto tx = min(cast<uint>(ix) / T, tx_count - 1u);
            const auto ty = min(cast<uint>(iy) / T, ty_count - 1u);
            const auto tile_origin_x = tx * T;
            const auto tile_origin_y = ty * T;
            const auto valid_w = min(T, w_u - tile_origin_x);
            const auto valid_h = min(T, h_u - tile_origin_y);
            const auto page_id = pt_offset + ty * tx_count + tx;

            const auto entry = page_table.read(page_id);
            $if((entry & vt_page_resident_bit) != 0u) {
              Float ox_f;
              Float oy_f;
              UInt bindless_base;
              Float inv_w;
              Float inv_h;
              emit_vt_pool_hit_coords(
                  cfg, slot_epoch, current_epoch, pool_idx, entry,
                  physical_tile_size, ox_f, oy_f, bindless_base, inv_w, inv_h);
              out.color = decode_vt_sample(
                  emit_vt_sample_linear(
                      atlas_heap, bindless_base, ox_f, oy_f,
                      tex_x, tex_y, tile_origin_x, tile_origin_y, valid_w,
                      valid_h, tile_border),
                  cfg.channel_swizzle, has_ranges, desc.decode_offset, entry, page_table);
            } $else {
              out.miss_page = page_id;
              emit_vt_record_miss_bitset(miss_bitset, page_id, warp_size);
            };
          };
        };
        return out;
      }};
  fn.set_name(name);
  return fn;
}

VirtualTextureCache::Impl::SampleCallable
VirtualTextureCache::Impl::record_general_sampler(
    std::uint32_t physical_tile_size,
    std::uint32_t tile_border,
    std::uint32_t logical_tile_size,
    luisa::string_view name,
    bool has_ranges,
    std::uint32_t warp_size) noexcept {
  VirtualTextureCache::Impl::SampleCallable fn{
      [physical_tile_size, tile_border, logical_tile_size, has_ranges,
       warp_size](
          BufferVar<VtPoolConfigGpu> pool_cfgs,
          BufferVar<VtImageDescGpu> descs,
          BufferUInt page_table,
          BufferUInt slot_epoch,
          BufferUInt current_epoch,
          BufferUInt miss_bitset,
          BindlessVar atlas_heap,
          UInt pool_idx,
          UInt binding_id,
          Float2 uv) noexcept {
        Var<VtSampleResult> out;
        out.color = make_float4(0.0f);
        out.miss_page = vt_invalid_page;
        const auto cfg = pool_cfgs.read(pool_idx);
        $if(cfg.num_atlases == 0u) {
          out.color = make_float4(1.0f, 0.0f, 1.0f, 1.0f);
        } $else {
          const auto desc = descs.read(binding_id);
          const auto w_u = desc.width;
          const auto h_u = desc.height;
          const auto w_f = cast<float>(w_u);
          const auto h_f = cast<float>(h_u);
          const auto tx_count = desc.tiles_x;
          const auto ty_count = desc.tiles_y;
          const auto pt_offset = desc.page_table_offset;
          const auto dyn_interp = desc.flags & vt_desc_interp_mask;
          const auto dyn_ext =
              (desc.flags & vt_desc_ext_mask) >> vt_desc_ext_shift;

          Bool clipped_out = def(false);
          const auto tex_x =
              vt_wrap_axis(uv.x, w_f, dyn_ext, &dyn_interp, clipped_out);
          const auto tex_y =
              vt_wrap_axis(uv.y, h_f, dyn_ext, &dyn_interp, clipped_out);

          $if(!clipped_out) {
            const auto ix = clamp(cast<int>(floor(tex_x)), 0, cast<int>(w_u) - 1);
            const auto iy = clamp(cast<int>(floor(tex_y)), 0, cast<int>(h_u) - 1);
            const auto T = UInt(logical_tile_size);
            const auto tx = min(cast<uint>(ix) / T, tx_count - 1u);
            const auto ty = min(cast<uint>(iy) / T, ty_count - 1u);
            const auto tile_origin_x = tx * T;
            const auto tile_origin_y = ty * T;
            const auto valid_w = min(T, w_u - tile_origin_x);
            const auto valid_h = min(T, h_u - tile_origin_y);
            const auto page_id = pt_offset + ty * tx_count + tx;

            const auto entry = page_table.read(page_id);
            $if((entry & vt_page_resident_bit) != 0u) {
              Float ox_f;
              Float oy_f;
              UInt bindless_base;
              Float inv_w;
              Float inv_h;
              emit_vt_pool_hit_coords(
                  cfg, slot_epoch, current_epoch, pool_idx, entry,
                  physical_tile_size, ox_f, oy_f, bindless_base, inv_w, inv_h);

              const auto sample_closest = [&] {
                const auto lx_u = cast<uint>(ix) - tile_origin_x;
                const auto ly_u = cast<uint>(iy) - tile_origin_y;
                const auto u_atlas =
                    (ox_f + static_cast<float>(tile_border) +
                     cast<float>(lx_u) + 0.5f) *
                    inv_w;
                const auto v_atlas =
                    (oy_f + static_cast<float>(tile_border) +
                     cast<float>(ly_u) + 0.5f) *
                    inv_h;
                return atlas_heap.tex2d(bindless_base + 1u)
                    .sample(make_float2(u_atlas, v_atlas));
              };

              const auto sample_cubic = [&] {
                auto cubic_axis = [&](Float ax, Float min_c, Float max_c,
                                      Float inv_ext) noexcept {
                  const auto x = ax - 0.5f;
                  const auto px = floor(x);
                  const auto a = x - px;
                  const auto w0 =
                      (1.0f / 6.0f) * (a * (a * (-a + 3.0f) - 3.0f) + 1.0f);
                  const auto w1 =
                      (1.0f / 6.0f) * (a * a * (3.0f * a - 6.0f) + 4.0f);
                  const auto w2 =
                      (1.0f / 6.0f) * (a * (a * (-3.0f * a + 3.0f) + 3.0f) + 1.0f);
                  const auto w3 = (1.0f / 6.0f) * a * a * a;
                  const auto g0 = w0 + w1;
                  const auto g1 = w2 + w3;
                  const auto h0 = w1 / g0 - 1.0f;
                  const auto h1 = w3 / g1 + 1.0f;
                  const auto c0 = clamp(px + h0 + 0.5f, min_c, max_c) * inv_ext;
                  const auto c1 = clamp(px + h1 + 0.5f, min_c, max_c) * inv_ext;
                  return make_float4(c0, c1, g0, g1);
                };
                const auto lx = tex_x - cast<float>(tile_origin_x);
                const auto ly = tex_y - cast<float>(tile_origin_y);
                const auto min_x = ox_f + 0.5f;
                const auto max_x = ox_f + cast<float>(valid_w) +
                                   static_cast<float>(2u * tile_border) - 0.5f;
                const auto min_y = oy_f + 0.5f;
                const auto max_y = oy_f + cast<float>(valid_h) +
                                   static_cast<float>(2u * tile_border) - 0.5f;
                const auto cx = cubic_axis(
                    ox_f + static_cast<float>(tile_border) + lx, min_x, max_x,
                    inv_w);
                const auto cy = cubic_axis(
                    oy_f + static_cast<float>(tile_border) + ly, min_y, max_y,
                    inv_h);
                auto tex = atlas_heap.tex2d(bindless_base);
                const auto s00 = tex.sample(make_float2(cx.x, cy.x));
                const auto s10 = tex.sample(make_float2(cx.y, cy.x));
                const auto s01 = tex.sample(make_float2(cx.x, cy.y));
                const auto s11 = tex.sample(make_float2(cx.y, cy.y));
                return cy.z * (cx.z * s00 + cx.w * s10) +
                       cy.w * (cx.z * s01 + cx.w * s11);
              };

              $if(dyn_interp == 0u) {
                out.color =
                    decode_vt_sample(sample_closest(), cfg.channel_swizzle, has_ranges, desc.decode_offset, entry, page_table);
              } $elif(dyn_interp == 1u) {
                out.color = decode_vt_sample(
                    emit_vt_sample_linear(
                        atlas_heap, bindless_base, ox_f, oy_f,
                        tex_x, tex_y, tile_origin_x, tile_origin_y, valid_w,
                        valid_h, tile_border),
                    cfg.channel_swizzle, has_ranges, desc.decode_offset, entry, page_table);
              } $else {
                out.color =
                    decode_vt_sample(sample_cubic(), cfg.channel_swizzle, has_ranges, desc.decode_offset, entry, page_table);
              };
            } $else {
              out.miss_page = page_id;
              emit_vt_record_miss_bitset(miss_bitset, page_id, warp_size);
            };
          };
        };
        return out;
      }};
  fn.set_name(name);
  return fn;
}

Bool VirtualTextureCache::Impl::is_resident(
    Expr<luisa::uint> page_id) const noexcept {
  if (_pages.empty()) {
    return def(true);
  }
  const auto total_pages = static_cast<luisa::uint>(_pages.size());
  const auto valid = page_id < total_pages;
  const auto safe_idx = ite(valid, page_id, 0u);
  return ite(valid,
             (_page_table->read(safe_idx) & vt_page_resident_bit) != 0u,
             true);
}

Float4 VirtualTextureCache::Impl::sample_2d_const(
    std::int32_t binding_id,
    Expr<luisa::float2> uv,
    UInt *miss_page_out,
    bool record_bitset,
    VtLodSampleInfo *lod_out) const noexcept {
  static_cast<void>(record_bitset);
  if (binding_id < 0 ||
      static_cast<std::size_t>(binding_id) >= _descs.size()) {
    return make_float4(1.0f, 0.0f, 1.0f, 1.0f);
  }
  const auto &desc = _descs[static_cast<std::size_t>(binding_id)];
  if ((desc.flags & vt_desc_flag_load_failed) != 0u ||
      (desc.flags & vt_desc_flag_virtual) == 0u) {
    return make_float4(1.0f, 0.0f, 1.0f, 1.0f);
  }
  const std::uint32_t interp = desc.flags & vt_desc_interp_mask;
  const std::uint32_t ext = (desc.flags & vt_desc_ext_mask) >> vt_desc_ext_shift;
  const std::optional<SampleCallable> *callable_ptr = nullptr;
  if (interp == 1u && ext == 0u && _sample_linear_repeat) {
    callable_ptr = &_sample_linear_repeat;
  } else if (interp == 1u && _sample_linear_any_ext) {
    callable_ptr = &_sample_linear_any_ext;
  } else if (_sample_general) {
    callable_ptr = &_sample_general;
  }
  if (callable_ptr == nullptr || !callable_ptr->has_value()) {
    return make_float4(1.0f, 0.0f, 1.0f, 1.0f);
  }
  const auto pool_idx = UInt(desc.pool_index);
  const auto res = (**callable_ptr)(
      _pool_configs, _image_descs_buffer, _page_table, _slot_epoch,
      _current_epoch, _miss_bitset, _atlas_heap, pool_idx,
      UInt(static_cast<std::uint32_t>(binding_id)), uv);
  if (miss_page_out != nullptr) {
    *miss_page_out =
        ite(*miss_page_out == vt_invalid_page, res.miss_page, *miss_page_out);
  }
  if (lod_out != nullptr) {
    lod_out->valid = (res.miss_page == vt_invalid_page);
    lod_out->continuous_lod = 0.0f;
    lod_out->requested_mip = 0.0f;
    lod_out->sampled_mip = 0.0f;
    lod_out->aniso_ratio = 1.0f;
    lod_out->tap_count = 1.0f;
  }
  return res.color;
}

Float4 VirtualTextureCache::Impl::sample_2d_dynamic(
    Expr<std::int32_t> image_texture_id,
    Expr<luisa::float2> uv,
    const BindlessArray &direct_heap,
    UInt *miss_page_out,
    bool record_bitset,
    VtLodSampleInfo *lod_out) const noexcept {
  static_cast<void>(record_bitset);
  Float4 result = def(make_float4(1.0f, 0.0f, 1.0f, 1.0f));
  if (_descs.empty()) {
    return result;
  }
  const auto count = static_cast<std::int32_t>(_descs.size());
  $if((image_texture_id >= 0) & (image_texture_id < count)) {
    const auto desc_idx = cast<luisa::uint>(image_texture_id);
    const auto desc = _image_descs_buffer->read(desc_idx);
    $if((desc.flags & vt_desc_flag_load_failed) == 0u) {
      const auto interp = desc.flags & vt_desc_interp_mask;
      $if((desc.flags & vt_desc_flag_virtual) != 0u) {
        if (_sample_general) {
          const auto pool_idx = desc.pool_index;
          const auto res = (*_sample_general)(
              _pool_configs, _image_descs_buffer, _page_table, _slot_epoch,
              _current_epoch, _miss_bitset, _atlas_heap, pool_idx, desc_idx,
              uv);
          if (miss_page_out != nullptr) {
            *miss_page_out = ite(*miss_page_out == vt_invalid_page,
                                 res.miss_page, *miss_page_out);
          }
          if (lod_out != nullptr) {
            lod_out->valid = (res.miss_page == vt_invalid_page);
            lod_out->continuous_lod = 0.0f;
            lod_out->requested_mip = 0.0f;
            lod_out->sampled_mip = 0.0f;
            lod_out->aniso_ratio = 1.0f;
            lod_out->tap_count = 1.0f;
          }
          result = res.color;
        }
      } $else {
        if (lod_out != nullptr) {
          lod_out->valid = Bool(true);
          lod_out->continuous_lod = 0.0f;
          lod_out->requested_mip = 0.0f;
          lod_out->sampled_mip = 0.0f;
          lod_out->aniso_ratio = 1.0f;
          lod_out->tap_count = 1.0f;
        }
        auto tex = direct_heap->tex2d(desc.direct_texture_slot);
        $if(interp == 2u) {
          result = sample_cycles_texture_2d_bicubic(
              tex, uv, [&](Float u, Float v) noexcept {
                return tex.sample(make_float2(u, v));
              });
        } $else {
          result = tex.sample(uv);
        };
      };
    };
  };
  return result;
}

void VirtualTextureCache::Impl::record_aux_miss(
    Expr<luisa::uint> page_id) const noexcept {
  if (_pages.empty()) {
    return;
  }
  const auto total_pages = static_cast<luisa::uint>(_pages.size());
  $if(page_id < total_pages) {
    emit_warp_aggregated_fetch_add(
        _aux_demand_hist, page_id, 1u, _warp_size);
  };
}

VirtualTextureCache::Impl::PreflightDemandCallable
VirtualTextureCache::Impl::record_preflight_demand_callable(
    std::uint32_t logical_tile_size,
    luisa::string_view name,
    std::uint32_t warp_size) noexcept {
  VirtualTextureCache::Impl::PreflightDemandCallable fn{
      [logical_tile_size, warp_size](
          BufferVar<VtImageDescGpu> descs,
          BufferUInt aux_demand_hist,
          UInt binding_id,
          Float2 uv,
          UInt weight) noexcept {
        const auto desc = descs.read(binding_id);
        $if(((desc.flags & vt_desc_flag_load_failed) == 0u) &
            ((desc.flags & vt_desc_flag_virtual) != 0u)) {
          const auto w_u = desc.width;
          const auto h_u = desc.height;
          const auto w_f = cast<float>(w_u);
          const auto h_f = cast<float>(h_u);
          const auto tx_count = desc.tiles_x;
          const auto ty_count = desc.tiles_y;
          const auto pt_offset = desc.page_table_offset;
          const auto dyn_interp = desc.flags & vt_desc_interp_mask;
          const auto dyn_ext =
              (desc.flags & vt_desc_ext_mask) >> vt_desc_ext_shift;

          Bool clipped_out = def(false);
          const auto tex_x =
              vt_wrap_axis(uv.x, w_f, dyn_ext, &dyn_interp, clipped_out);
          const auto tex_y =
              vt_wrap_axis(uv.y, h_f, dyn_ext, &dyn_interp, clipped_out);

          $if(!clipped_out) {
            const auto ix = clamp(cast<int>(floor(tex_x)), 0, cast<int>(w_u) - 1);
            const auto iy = clamp(cast<int>(floor(tex_y)), 0, cast<int>(h_u) - 1);
            const auto T = UInt(logical_tile_size);
            const auto tx = min(cast<uint>(ix) / T, tx_count - 1u);
            const auto ty = min(cast<uint>(iy) / T, ty_count - 1u);
            const auto page_id = pt_offset + ty * tx_count + tx;
            emit_warp_aggregated_fetch_add(
                aux_demand_hist, page_id, weight, warp_size);
          };
        };
      }};
  fn.set_name(name);
  return fn;
}

void VirtualTextureCache::Impl::record_preflight_demand_2d(
    Expr<std::int32_t> image_texture_id,
    Expr<luisa::float2> uv,
    Expr<luisa::uint> weight) const noexcept {
  if (_descs.empty() || !_preflight_demand_callable || _pages.empty()) {
    return;
  }
  const auto count = static_cast<std::int32_t>(_descs.size());
  $if((image_texture_id >= 0) & (image_texture_id < count)) {
    (*_preflight_demand_callable)(
        _image_descs_buffer, _aux_demand_hist,
        cast<luisa::uint>(image_texture_id), uv, weight);
  };
}

VirtualTextureCache::Impl::SampleMipCallable
VirtualTextureCache::Impl::record_mip_sampler(
    std::uint32_t physical_tile_size,
    std::uint32_t tile_border,
    std::uint32_t logical_tile_size,
    bool linear_repeat_only,
    luisa::string_view name,
    bool has_ranges,
    std::uint32_t warp_size) noexcept {
  VirtualTextureCache::Impl::SampleMipCallable fn{
      [physical_tile_size, tile_border, logical_tile_size, linear_repeat_only, has_ranges,
       warp_size](
          BufferVar<VtPoolConfigGpu> pool_cfgs,
          BufferVar<VtImageDescGpu> descs,
          BufferVar<VtMipLevelGpu> mip_levels,
          BufferUInt page_table,
          BufferUInt slot_epoch,
          BufferUInt current_epoch,
          BufferUInt miss_bitset,
          BindlessVar atlas_heap,
          UInt pool_idx,
          UInt binding_id,
          Float2 uv,
          Float2 duv_dx,
          Float2 duv_dy) noexcept {
        Var<VtSampleLodResult> out;
        out.color = make_float4(0.0f);
        out.miss_page = vt_invalid_page;
        out.continuous_lod = 0.0f;
        out.requested_mip = 0.0f;
        out.sampled_mip = 0.0f;
        out.aniso_ratio = 1.0f;
        out.tap_count = 1u;
        out.lod_valid = 0u;
        const auto cfg = pool_cfgs.read(pool_idx);
        $if(cfg.num_atlases == 0u) {
          out.color = make_float4(1.0f, 0.0f, 1.0f, 1.0f);
        } $else {
          const auto desc = descs.read(binding_id);
          const auto dyn_interp = desc.flags & vt_desc_interp_mask;
          const auto dyn_ext =
              (desc.flags & vt_desc_ext_mask) >> vt_desc_ext_shift;
          const auto mip_count = max(desc.mip_count, 1u);
          const auto lod = vt_compute_isotropic_lod(
              duv_dx, duv_dy, desc.width, desc.height, mip_count);
          const auto fp_iso = vt_compute_anisotropic_lod_and_axis(
              duv_dx, duv_dy, desc.width, desc.height, mip_count, 1u);
          const Bool is_closest =
              linear_repeat_only ? Bool(false) : (dyn_interp == 0u);
          const auto sel = vt_select_mip_levels(lod, mip_count, is_closest);
          out.continuous_lod = fp_iso.unclamped_lod;
          out.requested_mip = select(
              cast<float>(sel.mip0),
              cast<float>(sel.mip0) + sel.frac,
              (sel.mip1 != sel.mip0) & (sel.frac > 0.0f));

          auto resolve_for_mip = [&](const Var<VtMipLevelGpu> &ml) noexcept {
            const UInt ext_mode = linear_repeat_only ? UInt(0u) : dyn_ext;
            const UInt *interp_ptr = linear_repeat_only ? nullptr : &dyn_interp;
            return vt_resolve_mip_page_coords(
                uv, ml.width, ml.height, ml.tiles_x, ml.tiles_y,
                ml.page_table_offset, logical_tile_size, ext_mode, interp_ptr);
          };

          auto sample_resident_coords =
              [&](const UInt &entry, const VtMipPageCoords &coords) noexcept {
                Float ox_f;
                Float oy_f;
                UInt bindless_base;
                Float inv_w;
                Float inv_h;
                emit_vt_pool_hit_coords(
                    cfg, slot_epoch, current_epoch, pool_idx, entry,
                    physical_tile_size, ox_f, oy_f, bindless_base, inv_w,
                    inv_h);
                if (linear_repeat_only) {
                  return decode_vt_sample(
                      emit_vt_sample_linear(
                          atlas_heap, bindless_base, ox_f, oy_f,
                          coords.tex_x, coords.tex_y, coords.tile_origin_x,
                          coords.tile_origin_y, coords.valid_w, coords.valid_h,
                          tile_border),
                      cfg.channel_swizzle, has_ranges, desc.decode_offset, entry, page_table);
                }
                auto sample_closest = [&] {
                  const auto lx_u = coords.texel_x - coords.tile_origin_x;
                  const auto ly_u = coords.texel_y - coords.tile_origin_y;
                  const auto u_atlas =
                      (ox_f + static_cast<float>(tile_border) +
                       cast<float>(lx_u) + 0.5f) *
                      inv_w;
                  const auto v_atlas =
                      (oy_f + static_cast<float>(tile_border) +
                       cast<float>(ly_u) + 0.5f) *
                      inv_h;
                  return atlas_heap.tex2d(bindless_base + 1u)
                      .sample(make_float2(u_atlas, v_atlas));
                };
                auto sample_cubic = [&] {
                  auto cubic_axis = [&](Float ax, Float min_c, Float max_c,
                                        Float inv_ext) noexcept {
                    const auto x = ax - 0.5f;
                    const auto px = floor(x);
                    const auto a = x - px;
                    const auto w0 =
                        (1.0f / 6.0f) * (a * (a * (-a + 3.0f) - 3.0f) + 1.0f);
                    const auto w1 =
                        (1.0f / 6.0f) * (a * a * (3.0f * a - 6.0f) + 4.0f);
                    const auto w2 =
                        (1.0f / 6.0f) * (a * (a * (-3.0f * a + 3.0f) + 3.0f) + 1.0f);
                    const auto w3 = (1.0f / 6.0f) * a * a * a;
                    const auto g0 = w0 + w1;
                    const auto g1 = w2 + w3;
                    const auto h0 = w1 / g0 - 1.0f;
                    const auto h1 = w3 / g1 + 1.0f;
                    const auto c0 = clamp(px + h0 + 0.5f, min_c, max_c) * inv_ext;
                    const auto c1 = clamp(px + h1 + 0.5f, min_c, max_c) * inv_ext;
                    return make_float4(c0, c1, g0, g1);
                  };
                  const auto lx =
                      coords.tex_x - cast<float>(coords.tile_origin_x);
                  const auto ly =
                      coords.tex_y - cast<float>(coords.tile_origin_y);
                  const auto min_x = ox_f + 0.5f;
                  const auto max_x = ox_f + cast<float>(coords.valid_w) +
                                     static_cast<float>(2u * tile_border) - 0.5f;
                  const auto min_y = oy_f + 0.5f;
                  const auto max_y = oy_f + cast<float>(coords.valid_h) +
                                     static_cast<float>(2u * tile_border) - 0.5f;
                  const auto cx = cubic_axis(
                      ox_f + static_cast<float>(tile_border) + lx, min_x, max_x,
                      inv_w);
                  const auto cy = cubic_axis(
                      oy_f + static_cast<float>(tile_border) + ly, min_y, max_y,
                      inv_h);
                  auto tex = atlas_heap.tex2d(bindless_base);
                  const auto s00 = tex.sample(make_float2(cx.x, cy.x));
                  const auto s10 = tex.sample(make_float2(cx.y, cy.x));
                  const auto s01 = tex.sample(make_float2(cx.x, cy.y));
                  const auto s11 = tex.sample(make_float2(cx.y, cy.y));
                  return cy.z * (cx.z * s00 + cx.w * s10) +
                         cy.w * (cx.z * s01 + cx.w * s11);
                };
                Float4 raw_col = make_float4(0.0f);
                $if(dyn_interp == 0u) {
                  raw_col = sample_closest();
                } $elif(dyn_interp == 1u) {
                  raw_col = emit_vt_sample_linear(
                      atlas_heap, bindless_base, ox_f, oy_f,
                      coords.tex_x, coords.tex_y, coords.tile_origin_x,
                      coords.tile_origin_y, coords.valid_w, coords.valid_h,
                      tile_border);
                } $else {
                  raw_col = sample_cubic();
                };
                return decode_vt_sample(raw_col, cfg.channel_swizzle, has_ranges, desc.decode_offset, entry, page_table);
              };

          const auto ml0 = mip_levels.read(desc.mip_table_offset + sel.mip0);
          const auto c0 = resolve_for_mip(ml0);
          $if(sel.mip1 == sel.mip0) {
            $if(!c0.clipped) {
              const auto entry0 = page_table.read(c0.page_id);
              $if((entry0 & vt_page_resident_bit) != 0u) {
                out.color = sample_resident_coords(entry0, c0);
                out.sampled_mip = out.requested_mip;
                out.lod_valid = 1u;
              } $else {
                out.miss_page = c0.page_id;
                emit_vt_record_miss_bitset(miss_bitset, c0.page_id, warp_size);
              };
            } $else {
              out.sampled_mip = out.requested_mip;
              out.lod_valid = 1u;
            };
          } $else {
            const auto ml1 = mip_levels.read(desc.mip_table_offset + sel.mip1);
            const auto c1 = resolve_for_mip(ml1);
            UInt entry0 = 0u;
            UInt entry1 = 0u;
            $if(!c0.clipped) { entry0 = page_table.read(c0.page_id); };
            $if(!c1.clipped) { entry1 = page_table.read(c1.page_id); };
            const Bool res0 = (!c0.clipped) & ((entry0 & vt_page_resident_bit) != 0u);
            const Bool res1 = (!c1.clipped) & ((entry1 & vt_page_resident_bit) != 0u);
            const Bool hit0 = c0.clipped | res0;
            const Bool hit1 = c1.clipped | res1;
            $if(hit0 & hit1) {
              Float4 col0 = make_float4(0.0f);
              Float4 col1 = make_float4(0.0f);
              $if(!c0.clipped) { col0 = sample_resident_coords(entry0, c0); };
              $if(!c1.clipped) { col1 = sample_resident_coords(entry1, c1); };
              out.color = lerp(col0, col1, sel.frac);
              out.sampled_mip = out.requested_mip;
              out.lod_valid = 1u;
            } $else {
              // Never substitute a resident coarse mip in final renders; stamp
              // slot_epoch on any resident partner so it survives while waiting.
              $if(res0) {
                emit_vt_stamp_slot_epoch(
                    cfg, slot_epoch, current_epoch, pool_idx, entry0);
              };
              $if(res1) {
                emit_vt_stamp_slot_epoch(
                    cfg, slot_epoch, current_epoch, pool_idx, entry1);
              };
              $if(!hit0) {
                out.miss_page = c0.page_id;
                emit_vt_record_miss_bitset(miss_bitset, c0.page_id, warp_size);
              };
              $if(!hit1) {
                $if(out.miss_page == vt_invalid_page) {
                  out.miss_page = c1.page_id;
                };
                emit_vt_record_miss_bitset(miss_bitset, c1.page_id, warp_size);
              };
            };
          };
        };
        return out;
      }};
  fn.set_name(name);
  return fn;
}

VirtualTextureCache::Impl::PreflightMipDemandCallable
VirtualTextureCache::Impl::record_preflight_mip_demand_callable(
    std::uint32_t logical_tile_size,
    luisa::string_view name,
    std::uint32_t warp_size) noexcept {
  VirtualTextureCache::Impl::PreflightMipDemandCallable fn{
      [logical_tile_size, warp_size](
          BufferVar<VtImageDescGpu> descs,
          BufferVar<VtMipLevelGpu> mip_levels,
          BufferUInt aux_demand_hist,
          UInt binding_id,
          Float2 uv,
          Float2 duv_dx,
          Float2 duv_dy,
          UInt weight) noexcept {
        const auto desc = descs.read(binding_id);
        $if(((desc.flags & vt_desc_flag_load_failed) == 0u) &
            ((desc.flags & vt_desc_flag_virtual) != 0u)) {
          const auto dyn_interp = desc.flags & vt_desc_interp_mask;
          const auto dyn_ext =
              (desc.flags & vt_desc_ext_mask) >> vt_desc_ext_shift;
          const auto mip_count = max(desc.mip_count, 1u);
          const auto lod = vt_compute_isotropic_lod(
              duv_dx, duv_dy, desc.width, desc.height, mip_count);
          const auto sel =
              vt_select_mip_levels(lod, mip_count, dyn_interp == 0u);
          const auto ml0 = mip_levels.read(desc.mip_table_offset + sel.mip0);
          const auto c0 = vt_resolve_mip_page_coords(
              uv, ml0.width, ml0.height, ml0.tiles_x, ml0.tiles_y,
              ml0.page_table_offset, logical_tile_size, dyn_ext, &dyn_interp);
          $if(!c0.clipped) {
            emit_warp_aggregated_fetch_add(
                aux_demand_hist, c0.page_id, weight, warp_size);
          };
          $if(sel.mip1 != sel.mip0) {
            const auto ml1 = mip_levels.read(desc.mip_table_offset + sel.mip1);
            const auto c1 = vt_resolve_mip_page_coords(
                uv, ml1.width, ml1.height, ml1.tiles_x, ml1.tiles_y,
                ml1.page_table_offset, logical_tile_size, dyn_ext, &dyn_interp);
            $if((!c1.clipped) & (c1.clipped | (c1.page_id != c0.page_id) | c0.clipped)) {
              emit_warp_aggregated_fetch_add(
                  aux_demand_hist, c1.page_id, weight, warp_size);
            };
          };
        };
      }};
  fn.set_name(name);
  return fn;
}

Float4 VirtualTextureCache::Impl::sample_2d_const_mip(
    std::int32_t binding_id,
    Expr<luisa::float2> uv,
    Expr<luisa::float2> duv_dx,
    Expr<luisa::float2> duv_dy,
    UInt *miss_page_out,
    bool record_bitset,
    VtLodSampleInfo *lod_out) const noexcept {
  if (!luisa_texture_mip_mode_uses_mipmaps(_options.mip_mode)) {
    return sample_2d_const(binding_id, uv, miss_page_out, record_bitset, lod_out);
  }
  static_cast<void>(record_bitset);
  if (binding_id < 0 ||
      static_cast<std::size_t>(binding_id) >= _descs.size()) {
    return make_float4(1.0f, 0.0f, 1.0f, 1.0f);
  }
  const auto &desc = _descs[static_cast<std::size_t>(binding_id)];
  if ((desc.flags & vt_desc_flag_load_failed) != 0u ||
      (desc.flags & vt_desc_flag_virtual) == 0u) {
    return make_float4(1.0f, 0.0f, 1.0f, 1.0f);
  }
  const std::uint32_t interp = desc.flags & vt_desc_interp_mask;
  const std::uint32_t ext = (desc.flags & vt_desc_ext_mask) >> vt_desc_ext_shift;
  const std::optional<SampleMipCallable> *callable_ptr = nullptr;
  if (interp == 1u && ext == 0u && _sample_mip_linear_repeat) {
    callable_ptr = &_sample_mip_linear_repeat;
  } else if (_sample_mip_general) {
    callable_ptr = &_sample_mip_general;
  }
  if (callable_ptr == nullptr || !callable_ptr->has_value()) {
    return make_float4(1.0f, 0.0f, 1.0f, 1.0f);
  }
  const auto res = (**callable_ptr)(
      _pool_configs, _image_descs_buffer, _mip_levels_buffer, _page_table,
      _slot_epoch, _current_epoch, _miss_bitset, _atlas_heap,
      UInt(desc.pool_index), UInt(static_cast<std::uint32_t>(binding_id)), uv,
      duv_dx, duv_dy);
  if (miss_page_out != nullptr) {
    *miss_page_out =
        ite(*miss_page_out == vt_invalid_page, res.miss_page, *miss_page_out);
  }
  if (lod_out != nullptr) {
    lod_out->valid = (res.lod_valid != 0u);
    lod_out->continuous_lod = res.continuous_lod;
    lod_out->requested_mip = res.requested_mip;
    lod_out->sampled_mip = res.sampled_mip;
    lod_out->aniso_ratio = res.aniso_ratio;
    lod_out->tap_count = cast<float>(res.tap_count);
  }
  return res.color;
}

Float4 VirtualTextureCache::Impl::sample_2d_dynamic_mip(
    Expr<std::int32_t> image_texture_id,
    Expr<luisa::float2> uv,
    Expr<luisa::float2> duv_dx,
    Expr<luisa::float2> duv_dy,
    const BindlessArray &direct_heap,
    UInt *miss_page_out,
    bool record_bitset,
    VtLodSampleInfo *lod_out) const noexcept {
  if (!luisa_texture_mip_mode_uses_mipmaps(_options.mip_mode)) {
    return sample_2d_dynamic(
        image_texture_id, uv, direct_heap, miss_page_out, record_bitset,
        lod_out);
  }
  static_cast<void>(record_bitset);
  Float4 result = def(make_float4(1.0f, 0.0f, 1.0f, 1.0f));
  if (_descs.empty()) {
    return result;
  }
  const auto count = static_cast<std::int32_t>(_descs.size());
  $if((image_texture_id >= 0) & (image_texture_id < count)) {
    const auto desc_idx = cast<luisa::uint>(image_texture_id);
    const auto desc = _image_descs_buffer->read(desc_idx);
    $if((desc.flags & vt_desc_flag_load_failed) == 0u) {
      const auto interp = desc.flags & vt_desc_interp_mask;
      $if((desc.flags & vt_desc_flag_virtual) != 0u) {
        if (_sample_mip_general) {
          const auto res = (*_sample_mip_general)(
              _pool_configs, _image_descs_buffer, _mip_levels_buffer,
              _page_table, _slot_epoch, _current_epoch, _miss_bitset,
              _atlas_heap, desc.pool_index, desc_idx, uv, duv_dx, duv_dy);
          if (miss_page_out != nullptr) {
            *miss_page_out = ite(*miss_page_out == vt_invalid_page,
                                 res.miss_page, *miss_page_out);
          }
          if (lod_out != nullptr) {
            lod_out->valid = (res.lod_valid != 0u);
            lod_out->continuous_lod = res.continuous_lod;
            lod_out->requested_mip = res.requested_mip;
            lod_out->sampled_mip = res.sampled_mip;
            lod_out->aniso_ratio = res.aniso_ratio;
            lod_out->tap_count = cast<float>(res.tap_count);
          }
          result = res.color;
        }
      } $else {
        if (lod_out != nullptr) {
          const auto mip_count = max(desc.mip_count, 1u);
          const auto lod = vt_compute_isotropic_lod(
              duv_dx, duv_dy, desc.width, desc.height, mip_count);
          const auto fp = vt_compute_anisotropic_lod_and_axis(
              duv_dx, duv_dy, desc.width, desc.height, mip_count, 1u);
          lod_out->valid = Bool(true);
          lod_out->continuous_lod = fp.unclamped_lod;
          lod_out->requested_mip = lod;
          lod_out->sampled_mip = lod;
          lod_out->aniso_ratio = 1.0f;
          lod_out->tap_count = 1.0f;
        }
        result = sample_direct_texture_2d_isotropic(
            direct_heap->tex2d(desc.direct_texture_slot), uv, duv_dx, duv_dy,
            desc.width, desc.height, desc.mip_count, interp);
      };
    };
  };
  return result;
}

void VirtualTextureCache::Impl::record_preflight_demand_2d(
    Expr<std::int32_t> image_texture_id,
    Expr<luisa::float2> uv,
    Expr<luisa::float2> duv_dx,
    Expr<luisa::float2> duv_dy,
    Expr<luisa::uint> weight) const noexcept {
  if (!luisa_texture_mip_mode_uses_mipmaps(_options.mip_mode) ||
      !_preflight_mip_demand_callable) {
    record_preflight_demand_2d(image_texture_id, uv, weight);
    return;
  }
  if (_descs.empty() || _pages.empty()) {
    return;
  }
  const auto count = static_cast<std::int32_t>(_descs.size());
  $if((image_texture_id >= 0) & (image_texture_id < count)) {
    (*_preflight_mip_demand_callable)(
        _image_descs_buffer, _mip_levels_buffer, _aux_demand_hist,
        cast<luisa::uint>(image_texture_id), uv, duv_dx, duv_dy, weight);
  };
}


Bool VirtualTextureCache::is_resident(Expr<luisa::uint> page_id) const noexcept {
  return _impl->is_resident(page_id);
}
Float4 VirtualTextureCache::sample_2d_const(
    std::int32_t binding_id,
    Expr<luisa::float2> uv,
    UInt *miss_page_out,
    bool record_bitset,
    VtLodSampleInfo *lod_out) const noexcept {
  return _impl->sample_2d_const(binding_id, uv, miss_page_out, record_bitset, lod_out);
}
Float4 VirtualTextureCache::sample_2d_dynamic(
    Expr<std::int32_t> image_texture_id,
    Expr<luisa::float2> uv,
    const BindlessArray &direct_heap,
    UInt *miss_page_out,
    bool record_bitset,
    VtLodSampleInfo *lod_out) const noexcept {
  return _impl->sample_2d_dynamic(image_texture_id, uv, direct_heap, miss_page_out, record_bitset, lod_out);
}
Float4 VirtualTextureCache::sample_2d_const_mip(
    std::int32_t binding_id,
    Expr<luisa::float2> uv,
    Expr<luisa::float2> duv_dx,
    Expr<luisa::float2> duv_dy,
    UInt *miss_page_out,
    bool record_bitset,
    VtLodSampleInfo *lod_out) const noexcept {
  return _impl->sample_2d_const_mip(
      binding_id, uv, duv_dx, duv_dy, miss_page_out, record_bitset, lod_out);
}
Float4 VirtualTextureCache::sample_2d_dynamic_mip(
    Expr<std::int32_t> image_texture_id,
    Expr<luisa::float2> uv,
    Expr<luisa::float2> duv_dx,
    Expr<luisa::float2> duv_dy,
    const BindlessArray &direct_heap,
    UInt *miss_page_out,
    bool record_bitset,
    VtLodSampleInfo *lod_out) const noexcept {
  return _impl->sample_2d_dynamic_mip(
      image_texture_id, uv, duv_dx, duv_dy, direct_heap, miss_page_out, record_bitset, lod_out);
}
void VirtualTextureCache::record_aux_miss(Expr<luisa::uint> page_id) const noexcept {
  _impl->record_aux_miss(page_id);
}
void VirtualTextureCache::record_preflight_demand_2d(
    Expr<std::int32_t> image_texture_id,
    Expr<luisa::float2> uv,
    Expr<luisa::uint> weight) const noexcept {
  _impl->record_preflight_demand_2d(image_texture_id, uv, weight);
}
void VirtualTextureCache::record_preflight_demand_2d(
    Expr<std::int32_t> image_texture_id,
    Expr<luisa::float2> uv,
    Expr<luisa::float2> duv_dx,
    Expr<luisa::float2> duv_dy,
    Expr<luisa::uint> weight) const noexcept {
  _impl->record_preflight_demand_2d(image_texture_id, uv, duv_dx, duv_dy, weight);
}

VirtualTextureCache::Impl::SamplePtexCallable
VirtualTextureCache::Impl::record_ptex_sampler(
    std::uint32_t physical_tile_size,
    std::uint32_t tile_border,
    std::uint32_t logical_tile_size,
    bool isotropic_mips,
    std::uint32_t max_anisotropy,
    bool virtual_mode,
    luisa::string_view name,
    std::uint32_t warp_size) noexcept {
  VirtualTextureCache::Impl::SamplePtexCallable fn{
      [physical_tile_size, tile_border, logical_tile_size, isotropic_mips,
       max_anisotropy, virtual_mode, warp_size](
          BufferVar<VtPoolConfigGpu> pool_cfgs,
          BufferVar<VtImageDescGpu> descs,
          BufferVar<VtPtexFaceGpu> ptex_faces,
          BufferVar<VtPtexMipGpu> ptex_mips,
          BufferVar<luisa::float4> ptex_const_faces,
          BufferUInt page_table,
          BufferUInt slot_epoch,
          BufferUInt current_epoch,
          BufferUInt miss_bitset,
          BindlessVar atlas_heap,
          UInt pool_idx,
          UInt binding_id,
          UInt face_id,
          Float2 uv,
          Float2 duv_dx,
          Float2 duv_dy) noexcept {
        Var<VtSampleLodResult> out;
        out.color = make_float4(0.0f);
        out.miss_page = vt_invalid_page;
        out.continuous_lod = 0.0f;
        out.requested_mip = 0.0f;
        out.sampled_mip = 0.0f;
        out.aniso_ratio = 1.0f;
        out.tap_count = 1u;
        out.lod_valid = 0u;
        const auto cfg = pool_cfgs.read(pool_idx);
        const auto desc = descs.read(binding_id);
        $if(((desc.flags & vt_desc_flag_ptex) == 0u) |
            ((desc.flags & vt_desc_flag_load_failed) != 0u) |
            (face_id >= desc.width)) {
          out.color = make_float4(1.0f, 0.0f, 1.0f, 1.0f);
        } $else {
          const auto face = ptex_faces.read(desc.page_table_offset + face_id);
          $if(face.mip_count == 0u) {
            const auto fp_const = vt_compute_anisotropic_lod_and_axis(
                duv_dx, duv_dy, 1u, 1u, 1u, 1u);
            // Constant faces are stored directly and need no atlas or page.
            out.color = ptex_const_faces.read(face.mip_or_const_offset);
            out.continuous_lod = fp_const.unclamped_lod;
            out.requested_mip = 0.0f;
            out.sampled_mip = 0.0f;
            out.aniso_ratio = 1.0f;
            out.tap_count = 1u;
            out.lod_valid = 1u;
          } $elif(cfg.num_atlases == 0u) {
            out.color = make_float4(1.0f, 0.0f, 1.0f, 1.0f);
          } $else {
            const auto uv_clamped = clamp(uv, make_float2(0.0f), make_float2(1.0f));
            const auto interp = desc.flags & vt_desc_interp_mask;
            const auto is_closest = (interp == 0u);

            struct PtexMipCoords {
              UInt page_id;
              Float lx;
              Float ly;
            };
            auto resolve_local_coords = [&](const Var<VtPtexMipGpu> &mip,
                                            const Float2 &sample_uv) noexcept {
              const auto ulog2 = mip.packed_info & 0xffu;
              const auto vlog2 = (mip.packed_info >> 8u) & 0xffu;
              const auto is_shelf = (mip.packed_info & (1u << 16u)) != 0u;
              const auto mw_u = 1u << ulog2;
              const auto mh_u = 1u << vlog2;
              const auto mw_f = cast<float>(mw_u);
              const auto mh_f = cast<float>(mh_u);
              const auto px = sample_uv.x * mw_f;
              const auto py = sample_uv.y * mh_f;
              UInt pid = 0u;
              Float lx = 0.0f;
              Float ly = 0.0f;
              $if(is_shelf) {
                pid = mip.page_offset;
                $if(is_closest) {
                  const auto ix = min(cast<uint>(floor(px)), mw_u - 1u);
                  const auto iy = min(cast<uint>(floor(py)), mh_u - 1u);
                  lx = cast<float>(mip.tiles_x + ix) + 0.5f;
                  ly = cast<float>(mip.tiles_y + iy) + 0.5f;
                } $else {
                  lx = cast<float>(mip.tiles_x) + px;
                  ly = cast<float>(mip.tiles_y) + py;
                };
              } $else {
                const auto L = UInt(logical_tile_size);
                const auto L_f = static_cast<float>(logical_tile_size);
                const auto B_f = static_cast<float>(tile_border);
                $if(is_closest) {
                  const auto ix = min(cast<uint>(floor(px)), mw_u - 1u);
                  const auto iy = min(cast<uint>(floor(py)), mh_u - 1u);
                  const auto tx = min(ix / L, mip.tiles_x - 1u);
                  const auto ty = min(iy / L, mip.tiles_y - 1u);
                  pid = mip.page_offset + ty * mip.tiles_x + tx;
                  lx = B_f + cast<float>(ix - tx * L) + 0.5f;
                  ly = B_f + cast<float>(iy - ty * L) + 0.5f;
                } $else {
                  const auto tx = min(cast<uint>(floor(px / L_f)), mip.tiles_x - 1u);
                  const auto ty = min(cast<uint>(floor(py / L_f)), mip.tiles_y - 1u);
                  pid = mip.page_offset + ty * mip.tiles_x + tx;
                  lx = B_f + (px - cast<float>(tx * L));
                  ly = B_f + (py - cast<float>(ty * L));
                };
              };
              return PtexMipCoords{std::move(pid), std::move(lx), std::move(ly)};
            };

            auto sample_resident_ptex = [&](const UInt &entry,
                                            const PtexMipCoords &c,
                                            bool stamp_epoch = true) noexcept {
              Float ox_f;
              Float oy_f;
              UInt bindless_base;
              Float inv_w;
              Float inv_h;
              emit_vt_pool_hit_coords(
                  cfg, slot_epoch, current_epoch, pool_idx, entry,
                  physical_tile_size, ox_f, oy_f, bindless_base, inv_w, inv_h,
                  virtual_mode && stamp_epoch);
              const auto coord =
                  make_float2((ox_f + c.lx) * inv_w, (oy_f + c.ly) * inv_h);
              Float4 raw = def(make_float4(0.0f));
              $if(is_closest) {
                raw = atlas_heap.tex2d(bindless_base + 1u).sample(coord);
              } $else {
                raw = atlas_heap.tex2d(bindless_base).sample(coord);
              };
              return apply_vt_pool_swizzle(raw, cfg.channel_swizzle);
            };

            const auto base_w = 1u << (face.packed_res & 0xffu);
            const auto base_h = 1u << ((face.packed_res >> 8u) & 0xffu);
            const auto mip_count = max(face.mip_count, 1u);

            if (!isotropic_mips) {
              const auto fp0 = vt_compute_anisotropic_lod_and_axis(
                  duv_dx, duv_dy, base_w, base_h, mip_count, 1u);
              out.continuous_lod = fp0.unclamped_lod;
              out.requested_mip = 0.0f;
              const auto mip = ptex_mips.read(face.mip_or_const_offset);
              const auto c0 = resolve_local_coords(mip, uv_clamped);
              const auto entry0 = page_table.read(c0.page_id);
              $if((entry0 & vt_page_resident_bit) != 0u) {
                out.color = sample_resident_ptex(entry0, c0);
                out.sampled_mip = 0.0f;
                out.lod_valid = 1u;
              } $else {
                if (virtual_mode) {
                  out.miss_page = c0.page_id;
                  emit_vt_record_miss_bitset(miss_bitset, c0.page_id, warp_size);
                }
              };
            } else {
              const std::uint32_t eff_max_aniso = std::max(max_anisotropy, 1u);
              const auto fp = vt_compute_anisotropic_lod_and_axis(
                  duv_dx, duv_dy, base_w, base_h, mip_count, eff_max_aniso);
              const auto sel =
                  vt_select_mip_levels(fp.lod, mip_count, is_closest);
              const Bool has_second_mip =
                  (sel.frac > 0.0f) & (sel.mip1 != sel.mip0);
              out.continuous_lod = fp.unclamped_lod;
              out.requested_mip = select(
                  cast<float>(sel.mip0),
                  cast<float>(sel.mip0) + sel.frac,
                  has_second_mip);
              out.aniso_ratio = fp.aniso_ratio;
              out.tap_count = fp.tap_count;

              auto sample_mip_footprint = [&](const UInt &mip_idx,
                                              Float4 &mip_col_out,
                                              Bool &mip_ok_out) noexcept {
                const auto mip =
                    ptex_mips.read(face.mip_or_const_offset + mip_idx);
                if (eff_max_aniso <= 1u) {
                  const auto c = resolve_local_coords(mip, uv_clamped);
                  const auto entry = page_table.read(c.page_id);
                  const Bool res = (entry & vt_page_resident_bit) != 0u;
                  $if(res) {
                    mip_col_out = sample_resident_ptex(entry, c);
                    mip_ok_out = true;
                  } $else {
                    mip_col_out = make_float4(0.0f);
                    mip_ok_out = false;
                    if (virtual_mode) {
                      $if(out.miss_page == vt_invalid_page) {
                        out.miss_page = c.page_id;
                      };
                      emit_vt_record_miss_bitset(miss_bitset, c.page_id, warp_size);
                    }
                  };
                  return;
                }

                const auto is_shelf = (mip.packed_info & (1u << 16u)) != 0u;
                $if(is_shelf) {
                  const auto entry = page_table.read(mip.page_offset);
                  const Bool res = (entry & vt_page_resident_bit) != 0u;
                  $if(res) {
                    Float ox_f;
                    Float oy_f;
                    UInt bindless_base;
                    Float inv_w;
                    Float inv_h;
                    emit_vt_pool_hit_coords(
                        cfg, slot_epoch, current_epoch, pool_idx, entry,
                        physical_tile_size, ox_f, oy_f, bindless_base, inv_w,
                        inv_h, virtual_mode);
                    const auto ulog2 = mip.packed_info & 0xffu;
                    const auto vlog2 = (mip.packed_info >> 8u) & 0xffu;
                    const auto mw_u = 1u << ulog2;
                    const auto mh_u = 1u << vlog2;
                    const auto mw_f = cast<float>(mw_u);
                    const auto mh_f = cast<float>(mh_u);
                    Float4 accum = make_float4(0.0f);
                    const Float taps_f = cast<float>(max(fp.tap_count, 1u));
                    $for(tap, fp.tap_count) {
                      const Float t_off =
                          (cast<float>(tap) + 0.5f) / taps_f - 0.5f;
                      const Float2 tap_uv = clamp(
                          uv_clamped + t_off * fp.major_span_uv,
                          make_float2(0.0f), make_float2(1.0f));
                      const Float px = tap_uv.x * mw_f;
                      const Float py = tap_uv.y * mh_f;
                      Float lx = 0.0f;
                      Float ly = 0.0f;
                      $if(is_closest) {
                        const auto ix = min(cast<uint>(floor(px)), mw_u - 1u);
                        const auto iy = min(cast<uint>(floor(py)), mh_u - 1u);
                        lx = cast<float>(mip.tiles_x + ix) + 0.5f;
                        ly = cast<float>(mip.tiles_y + iy) + 0.5f;
                      } $else {
                        lx = cast<float>(mip.tiles_x) + px;
                        ly = cast<float>(mip.tiles_y) + py;
                      };
                      const auto coord = make_float2(
                          (ox_f + lx) * inv_w, (oy_f + ly) * inv_h);
                      Float4 raw = def(make_float4(0.0f));
                      $if(is_closest) {
                        raw = atlas_heap.tex2d(bindless_base + 1u).sample(coord);
                      } $else {
                        raw = atlas_heap.tex2d(bindless_base).sample(coord);
                      };
                      accum += apply_vt_pool_swizzle(raw, cfg.channel_swizzle);
                    };
                    mip_col_out = accum / taps_f;
                    mip_ok_out = true;
                  } $else {
                    mip_col_out = make_float4(0.0f);
                    mip_ok_out = false;
                    if (virtual_mode) {
                      $if(out.miss_page == vt_invalid_page) {
                        out.miss_page = mip.page_offset;
                      };
                      emit_vt_record_miss_bitset(miss_bitset, mip.page_offset, warp_size);
                    }
                  };
                } $else {
                  Float4 accum = make_float4(0.0f);
                  Bool all_taps_ok = true;
                  const Float taps_f = cast<float>(max(fp.tap_count, 1u));
                  $for(tap, fp.tap_count) {
                    const Float t_off =
                        (cast<float>(tap) + 0.5f) / taps_f - 0.5f;
                    const Float2 tap_uv = clamp(
                        uv_clamped + t_off * fp.major_span_uv,
                        make_float2(0.0f), make_float2(1.0f));
                    const auto c = resolve_local_coords(mip, tap_uv);
                    const auto entry = page_table.read(c.page_id);
                    $if((entry & vt_page_resident_bit) != 0u) {
                      accum += sample_resident_ptex(entry, c);
                    } $else {
                      all_taps_ok = false;
                      if (virtual_mode) {
                        $if(out.miss_page == vt_invalid_page) {
                          out.miss_page = c.page_id;
                        };
                        emit_vt_record_miss_bitset(miss_bitset, c.page_id, warp_size);
                      }
                    };
                  };
                  mip_ok_out = all_taps_ok;
                  mip_col_out = select(
                      make_float4(0.0f), accum / taps_f, all_taps_ok);
                };
              };

              Float4 col0 = make_float4(0.0f);
              Bool ok0 = false;
              sample_mip_footprint(sel.mip0, col0, ok0);
              $if(!has_second_mip) {
                $if(ok0) {
                  out.color = col0;
                  out.sampled_mip = out.requested_mip;
                  out.lod_valid = 1u;
                };
              } $else {
                Float4 col1 = make_float4(0.0f);
                Bool ok1 = false;
                sample_mip_footprint(sel.mip1, col1, ok1);
                $if(ok0 & ok1) {
                  out.color = lerp(col0, col1, sel.frac);
                  out.sampled_mip = out.requested_mip;
                  out.lod_valid = 1u;
                };
              };
            }
          };
        };
        return out;
      }};
  fn.set_name(name);
  return fn;
}

VirtualTextureCache::Impl::PreflightPtexDemandCallable
VirtualTextureCache::Impl::record_preflight_ptex_demand_callable(
    std::uint32_t logical_tile_size,
    bool isotropic_mips,
    std::uint32_t max_anisotropy,
    luisa::string_view name,
    std::uint32_t warp_size) noexcept {
  VirtualTextureCache::Impl::PreflightPtexDemandCallable fn{
      [logical_tile_size, isotropic_mips, max_anisotropy,
       warp_size](
          BufferVar<VtImageDescGpu> descs,
          BufferVar<VtPtexFaceGpu> ptex_faces,
          BufferVar<VtPtexMipGpu> ptex_mips,
          BufferUInt aux_demand_hist,
          UInt binding_id,
          UInt face_id,
          Float2 uv,
          Float2 duv_dx,
          Float2 duv_dy,
          UInt weight) noexcept {
        const auto desc = descs.read(binding_id);
        $if(((desc.flags & vt_desc_flag_ptex) != 0u) &
            ((desc.flags & vt_desc_flag_load_failed) == 0u) &
            (face_id < desc.width)) {
          const auto face = ptex_faces.read(desc.page_table_offset + face_id);
          $if(face.mip_count > 0u) {
            const auto uv_clamped = clamp(
                uv, make_float2(0.0f), make_float2(1.0f));
            auto resolve_page_id_at = [&](const Var<VtPtexMipGpu> &mip,
                                          const Float2 &sample_uv) noexcept {
              const auto is_shelf = (mip.packed_info & (1u << 16u)) != 0u;
              UInt pid = 0u;
              $if(is_shelf) {
                pid = mip.page_offset;
              } $else {
                const auto mw_f = cast<float>(1u << (mip.packed_info & 0xffu));
                const auto mh_f =
                    cast<float>(1u << ((mip.packed_info >> 8u) & 0xffu));
                const auto L_f = static_cast<float>(logical_tile_size);
                const auto tx = min(
                    cast<uint>(floor((sample_uv.x * mw_f) / L_f)),
                    mip.tiles_x - 1u);
                const auto ty = min(
                    cast<uint>(floor((sample_uv.y * mh_f) / L_f)),
                    mip.tiles_y - 1u);
                pid = mip.page_offset + ty * mip.tiles_x + tx;
              };
              return pid;
            };
            if (!isotropic_mips) {
              const auto mip0 = ptex_mips.read(face.mip_or_const_offset);
              const auto p0 = resolve_page_id_at(mip0, uv_clamped);
              emit_warp_aggregated_fetch_add(
                  aux_demand_hist, p0, weight, warp_size);
            } else {
              const auto is_closest = (desc.flags & vt_desc_interp_mask) == 0u;
              const auto base_w = 1u << (face.packed_res & 0xffu);
              const auto base_h = 1u << ((face.packed_res >> 8u) & 0xffu);
              const auto mip_count = max(face.mip_count, 1u);
              const std::uint32_t eff_max_aniso = std::max(max_anisotropy, 1u);
              const auto fp = vt_compute_anisotropic_lod_and_axis(
                  duv_dx, duv_dy, base_w, base_h, mip_count, eff_max_aniso);
              const auto sel =
                  vt_select_mip_levels(fp.lod, mip_count, is_closest);
              auto demand_mip_taps = [&](const UInt &mip_idx) noexcept {
                const auto mip =
                    ptex_mips.read(face.mip_or_const_offset + mip_idx);
                if (eff_max_aniso <= 1u) {
                  const auto p = resolve_page_id_at(mip, uv_clamped);
                  emit_warp_aggregated_fetch_add(
                      aux_demand_hist, p, weight, warp_size);
                  return;
                }
                const auto is_shelf = (mip.packed_info & (1u << 16u)) != 0u;
                $if(is_shelf) {
                  emit_warp_aggregated_fetch_add(
                      aux_demand_hist, mip.page_offset, weight, warp_size);
                } $else {
                  UInt last_pid = vt_invalid_page;
                  const Float taps_f = cast<float>(max(fp.tap_count, 1u));
                  $for(tap, fp.tap_count) {
                    const Float t_off =
                        (cast<float>(tap) + 0.5f) / taps_f - 0.5f;
                    const Float2 tap_uv = clamp(
                        uv_clamped + t_off * fp.major_span_uv,
                        make_float2(0.0f), make_float2(1.0f));
                    const auto p = resolve_page_id_at(mip, tap_uv);
                    $if(p != last_pid) {
                      emit_warp_aggregated_fetch_add(
                          aux_demand_hist, p, weight, warp_size);
                      last_pid = p;
                    };
                  };
                };
              };
              demand_mip_taps(sel.mip0);
              $if((sel.frac > 0.0f) & (sel.mip1 != sel.mip0)) {
                demand_mip_taps(sel.mip1);
              };
            }
          };
        };
      }};
  fn.set_name(name);
  return fn;
}

Float4 VirtualTextureCache::Impl::sample_ptex_const(
    std::int32_t binding_id,
    Expr<luisa::uint> face_id,
    Expr<luisa::float2> uv,
    Expr<luisa::float2> duv_dx,
    Expr<luisa::float2> duv_dy,
    UInt *miss_page_out,
    bool record_bitset,
    VtLodSampleInfo *lod_out) const noexcept {
  static_cast<void>(record_bitset);
  if (binding_id < 0 ||
      static_cast<std::size_t>(binding_id) >= _descs.size() ||
      !_has_ptex_images) {
    return make_float4(1.0f, 0.0f, 1.0f, 1.0f);
  }
  const auto &desc = _descs[static_cast<std::size_t>(binding_id)];
  if ((desc.flags & vt_desc_flag_ptex) == 0u ||
      (desc.flags & vt_desc_flag_load_failed) != 0u ||
      (desc.flags & vt_desc_flag_virtual) == 0u) {
    return make_float4(1.0f, 0.0f, 1.0f, 1.0f);
  }
  const auto &fn =
      (_options.mip_mode == LuisaTextureMipMode::anisotropic)
          ? _sample_ptex_aniso
          : ((_options.mip_mode == LuisaTextureMipMode::isotropic)
                 ? _sample_ptex_iso
                 : _sample_ptex_mip0);
  if (!fn) {
    return make_float4(1.0f, 0.0f, 1.0f, 1.0f);
  }
  const auto res = (*fn)(
      _pool_configs, _image_descs_buffer, _ptex_faces_buffer, _ptex_mips_buffer,
      _ptex_const_faces_buffer, _page_table, _slot_epoch, _current_epoch,
      _miss_bitset, _atlas_heap, UInt(desc.pool_index),
      UInt(static_cast<std::uint32_t>(binding_id)), face_id, uv, duv_dx,
      duv_dy);
  if (miss_page_out != nullptr) {
    *miss_page_out =
        ite(*miss_page_out == vt_invalid_page, res.miss_page, *miss_page_out);
  }
  if (lod_out != nullptr) {
    lod_out->valid = (res.lod_valid != 0u);
    lod_out->continuous_lod = res.continuous_lod;
    lod_out->requested_mip = res.requested_mip;
    lod_out->sampled_mip = res.sampled_mip;
    lod_out->aniso_ratio = res.aniso_ratio;
    lod_out->tap_count = cast<float>(res.tap_count);
  }
  return res.color;
}

Float4 VirtualTextureCache::Impl::sample_ptex_dynamic(
    Expr<std::int32_t> image_texture_id,
    Expr<luisa::uint> face_id,
    Expr<luisa::float2> uv,
    Expr<luisa::float2> duv_dx,
    Expr<luisa::float2> duv_dy,
    UInt *miss_page_out,
    bool record_bitset,
    VtLodSampleInfo *lod_out) const noexcept {
  static_cast<void>(record_bitset);
  Float4 result = def(make_float4(1.0f, 0.0f, 1.0f, 1.0f));
  if (_descs.empty() || !_has_ptex_images) {
    return result;
  }
  const auto &fn =
      (_options.mip_mode == LuisaTextureMipMode::anisotropic)
          ? _sample_ptex_aniso
          : ((_options.mip_mode == LuisaTextureMipMode::isotropic)
                 ? _sample_ptex_iso
                 : _sample_ptex_mip0);
  if (!fn) {
    return result;
  }
  const auto count = static_cast<std::int32_t>(_descs.size());
  $if((image_texture_id >= 0) & (image_texture_id < count)) {
    const auto desc_idx = cast<luisa::uint>(image_texture_id);
    const auto desc = _image_descs_buffer->read(desc_idx);
    $if(((desc.flags & vt_desc_flag_ptex) != 0u) &
        ((desc.flags & vt_desc_flag_load_failed) == 0u) &
        ((desc.flags & vt_desc_flag_virtual) != 0u)) {
      const auto res = (*fn)(
          _pool_configs, _image_descs_buffer, _ptex_faces_buffer,
          _ptex_mips_buffer, _ptex_const_faces_buffer, _page_table, _slot_epoch,
          _current_epoch, _miss_bitset, _atlas_heap, desc.pool_index, desc_idx,
          face_id, uv, duv_dx, duv_dy);
      if (miss_page_out != nullptr) {
        *miss_page_out = ite(*miss_page_out == vt_invalid_page,
                             res.miss_page, *miss_page_out);
      }
      if (lod_out != nullptr) {
        lod_out->valid = (res.lod_valid != 0u);
        lod_out->continuous_lod = res.continuous_lod;
        lod_out->requested_mip = res.requested_mip;
        lod_out->sampled_mip = res.sampled_mip;
        lod_out->aniso_ratio = res.aniso_ratio;
        lod_out->tap_count = cast<float>(res.tap_count);
      }
      result = res.color;
    };
  };
  return result;
}

void VirtualTextureCache::Impl::record_preflight_demand_ptex(
    Expr<std::int32_t> image_texture_id,
    Expr<luisa::uint> face_id,
    Expr<luisa::float2> uv,
    Expr<luisa::float2> duv_dx,
    Expr<luisa::float2> duv_dy,
    Expr<luisa::uint> weight) const noexcept {
  if (_descs.empty() || _pages.empty() || !_has_ptex_images) {
    return;
  }
  const auto &fn =
      (_options.mip_mode == LuisaTextureMipMode::anisotropic)
          ? _preflight_ptex_aniso
          : ((_options.mip_mode == LuisaTextureMipMode::isotropic)
                 ? _preflight_ptex_iso
                 : _preflight_ptex_mip0);
  if (!fn) {
    return;
  }
  const auto count = static_cast<std::int32_t>(_descs.size());
  $if((image_texture_id >= 0) & (image_texture_id < count)) {
    (*fn)(_image_descs_buffer, _ptex_faces_buffer, _ptex_mips_buffer,
          _aux_demand_hist, cast<luisa::uint>(image_texture_id), face_id, uv,
          duv_dx, duv_dy, weight);
  };
}

Float4 VirtualTextureCache::sample_ptex_const(
    std::int32_t binding_id,
    Expr<luisa::uint> face_id,
    Expr<luisa::float2> uv,
    Expr<luisa::float2> duv_dx,
    Expr<luisa::float2> duv_dy,
    UInt *miss_page_out,
    bool record_bitset,
    VtLodSampleInfo *lod_out) const noexcept {
  return _impl->sample_ptex_const(
      binding_id, face_id, uv, duv_dx, duv_dy, miss_page_out, record_bitset,
      lod_out);
}

Float4 VirtualTextureCache::sample_ptex_dynamic(
    Expr<std::int32_t> image_texture_id,
    Expr<luisa::uint> face_id,
    Expr<luisa::float2> uv,
    Expr<luisa::float2> duv_dx,
    Expr<luisa::float2> duv_dy,
    UInt *miss_page_out,
    bool record_bitset,
    VtLodSampleInfo *lod_out) const noexcept {
  return _impl->sample_ptex_dynamic(
      image_texture_id, face_id, uv, duv_dx, duv_dy, miss_page_out,
      record_bitset, lod_out);
}

void VirtualTextureCache::record_preflight_demand_ptex(
    Expr<std::int32_t> image_texture_id,
    Expr<luisa::uint> face_id,
    Expr<luisa::float2> uv,
    Expr<luisa::float2> duv_dx,
    Expr<luisa::float2> duv_dy,
    Expr<luisa::uint> weight) const noexcept {
  _impl->record_preflight_demand_ptex(
      image_texture_id, face_id, uv, duv_dx, duv_dy, weight);
}

Float4 DirectPtexStore::Impl::sample_ptex_const(
    std::int32_t binding_id,
    Expr<luisa::uint> face_id,
    Expr<luisa::float2> uv,
    Expr<luisa::float2> duv_dx,
    Expr<luisa::float2> duv_dy,
    VtLodSampleInfo *lod_out) const noexcept {
  if (!_has_ptex_images || binding_id < 0 ||
      static_cast<std::size_t>(binding_id) >= _descs.size()) {
    return make_float4(1.0f, 0.0f, 1.0f, 1.0f);
  }
  const auto &desc = _descs[static_cast<std::size_t>(binding_id)];
  if ((desc.flags & vt_desc_flag_ptex) == 0u ||
      (desc.flags & vt_desc_flag_load_failed) != 0u) {
    return make_float4(1.0f, 0.0f, 1.0f, 1.0f);
  }
  const auto &fn =
      (_mip_mode == LuisaTextureMipMode::anisotropic)
          ? _sample_ptex_aniso
          : ((_mip_mode == LuisaTextureMipMode::isotropic)
                 ? _sample_ptex_iso
                 : _sample_ptex_mip0);
  if (!fn) {
    return make_float4(1.0f, 0.0f, 1.0f, 1.0f);
  }
  const auto res = (*fn)(
      _pool_configs, _image_descs_buffer, _ptex_faces_buffer, _ptex_mips_buffer,
      _ptex_const_faces_buffer, _page_table, _dummy_u32, _dummy_u32,
      _dummy_u32, _atlas_heap, UInt(desc.pool_index),
      UInt(static_cast<std::uint32_t>(binding_id)), face_id, uv, duv_dx,
      duv_dy);
  if (lod_out != nullptr) {
    lod_out->valid = (res.lod_valid != 0u);
    lod_out->continuous_lod = res.continuous_lod;
    lod_out->requested_mip = res.requested_mip;
    lod_out->sampled_mip = res.sampled_mip;
    lod_out->aniso_ratio = res.aniso_ratio;
    lod_out->tap_count = cast<float>(res.tap_count);
  }
  return res.color;
}

Float4 DirectPtexStore::Impl::sample_ptex_dynamic(
    Expr<std::int32_t> image_texture_id,
    Expr<luisa::uint> face_id,
    Expr<luisa::float2> uv,
    Expr<luisa::float2> duv_dx,
    Expr<luisa::float2> duv_dy,
    VtLodSampleInfo *lod_out) const noexcept {
  Float4 result = def(make_float4(1.0f, 0.0f, 1.0f, 1.0f));
  if (!_has_ptex_images || _descs.empty()) {
    return result;
  }
  const auto &fn =
      (_mip_mode == LuisaTextureMipMode::anisotropic)
          ? _sample_ptex_aniso
          : ((_mip_mode == LuisaTextureMipMode::isotropic)
                 ? _sample_ptex_iso
                 : _sample_ptex_mip0);
  if (!fn) {
    return result;
  }
  const auto count = static_cast<std::int32_t>(_descs.size());
  $if((image_texture_id >= 0) & (image_texture_id < count)) {
    const auto desc_idx = cast<luisa::uint>(image_texture_id);
    const auto desc = _image_descs_buffer->read(desc_idx);
    $if(((desc.flags & vt_desc_flag_ptex) != 0u) &
        ((desc.flags & vt_desc_flag_load_failed) == 0u)) {
      const auto res = (*fn)(
          _pool_configs, _image_descs_buffer, _ptex_faces_buffer,
          _ptex_mips_buffer, _ptex_const_faces_buffer, _page_table, _dummy_u32,
          _dummy_u32, _dummy_u32, _atlas_heap, desc.pool_index, desc_idx, face_id,
          uv, duv_dx, duv_dy);
      if (lod_out != nullptr) {
        lod_out->valid = (res.lod_valid != 0u);
        lod_out->continuous_lod = res.continuous_lod;
        lod_out->requested_mip = res.requested_mip;
        lod_out->sampled_mip = res.sampled_mip;
        lod_out->aniso_ratio = res.aniso_ratio;
        lod_out->tap_count = cast<float>(res.tap_count);
      }
      result = res.color;
    };
  };
  return result;
}

Float4 DirectPtexStore::sample_ptex_const(
    std::int32_t binding_id,
    Expr<luisa::uint> face_id,
    Expr<luisa::float2> uv,
    Expr<luisa::float2> duv_dx,
    Expr<luisa::float2> duv_dy,
    VtLodSampleInfo *lod_out) const noexcept {
  return _impl->sample_ptex_const(
      binding_id, face_id, uv, duv_dx, duv_dy, lod_out);
}

Float4 DirectPtexStore::sample_ptex_dynamic(
    Expr<std::int32_t> image_texture_id,
    Expr<luisa::uint> face_id,
    Expr<luisa::float2> uv,
    Expr<luisa::float2> duv_dx,
    Expr<luisa::float2> duv_dy,
    VtLodSampleInfo *lod_out) const noexcept {
  return _impl->sample_ptex_dynamic(
      image_texture_id, face_id, uv, duv_dx, duv_dy, lod_out);
}

} // namespace psycles::luisa_backend::detail
