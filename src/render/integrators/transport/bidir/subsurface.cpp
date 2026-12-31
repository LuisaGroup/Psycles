// SPDX-License-Identifier: Apache-2.0
#include "subsurface.h"

#include "../subsurface/intersection.h"
#include "../subsurface/random_walk.h"
#include "../surface/ray_portal.h"
#include "../surface/geometry/binding.h"
#include "../../../shaders/lobes/scattering.h"
#include "../../../shaders/lobes/scattering_ops.h"
#include "../../../shaders/closures/basic.h"
#include "../../../shaders/closures/subsurface_exit.h"
#include "../../../shaders/context/shadow.h"
#include "../../../world/geometry/indexed_quad_subsurface.h"

#include <psycles/compiler/svm/closure_usage.h>
#include <psycles/core/constants.h>
#include <psycles/core/device/directions.h>
#include <psycles/core/device/lookup3.h>
#include <psycles/core/device/transform.h>
#include <psycles/render/shaders/phases/distribution.h>
#include <psycles/render/integrators/transport/state.h>
#include <psycles/render/integrators/transport/subsurface/beam_diffusion.h>
#include <psycles/render/shaders/lobes/scattering.h>
#include <psycles/render/shaders/lobes/visible_normal.h>
#include <psycles/render/path_flags.h>
#include <psycles/render/shaders/closures/bsdf_tables.h>
#include <psycles/render/shaders/closures/closure.h>

#include <algorithm>
#include <array>

namespace psycles::render::detail::bidir {
namespace {

namespace abi = compiler::svm;
namespace cc = shaders::closure;
namespace beam = scene::beam_diffusion;
namespace rw_state = integrators::transport::state;

inline constexpr std::uint32_t kBurleyMaxHits = 4u;
inline constexpr float kBurleyTruncate = 16.0f;
inline constexpr float kBurleyTruncateCdf = 0.9963790093708328f;
inline constexpr std::uint32_t kMaxWalkSteps = 256u;
inline constexpr std::uint32_t kSimilarityLevel = 9u;
inline constexpr float kWalkThroughputEps = 1.0e-6f;

[[nodiscard]] std::uint64_t surface_closure_mask(const SceneData &scene) noexcept {
  if (!scene.shader_runtime) {
    return ~0ull;
  }
  return scene.shader_runtime->compilation.surface_closure_usage.surface_closure_mask;
}

[[nodiscard]] UInt lcg_step_u(UInt &state) noexcept {
  state = 1103515245u * state + 12345u;
  return state;
}

template<typename Value>
void cond_swap(Value &left, Value &right, const Bool &pred) noexcept {
  const auto l = left;
  const auto r = right;
  left = select(l, r, pred);
  right = select(r, l, pred);
}

template<typename ArrayT, typename Rhs>
void store_slot(ArrayT &slots, const UInt &index, Rhs &&value) noexcept {
  for (std::uint32_t i = 0u; i < kBurleyMaxHits; ++i) {
    slots[i] = select(slots[i], value, index == i);
  }
}

template<typename ArrayT>
[[nodiscard]] auto load_slot(const ArrayT &slots, const UInt &index) noexcept {
  auto v = slots[0u];
  for (std::uint32_t i = 1u; i < kBurleyMaxHits; ++i) {
    v = select(v, slots[i], index == i);
  }
  return v;
}

[[nodiscard]] Float3 triangle_world_normal(
    const std::shared_ptr<SceneData> &scene,
    const UInt &inst_id,
    const UInt &prim_id,
    const Bool &backfacing) noexcept {
  const auto resolved = resolve_bidir_instance(scene, inst_id);
  const auto inst = scene->instance_buffer->read(resolved.template_inst);
  const auto geom_gpu = scene->geometry_buffer->read(inst.geometry_index);
  Float3 p0 = make_float3(0.0f);
  Float3 p1 = make_float3(0.0f);
  Float3 p2 = make_float3(0.0f);
  if (scene->indexed_quads) {
    $if(indexed::is_primitive(*scene, geom_gpu.source_primitive_offset)) {
      const auto obj = scene->shader_runtime->objects->read_object(inst.source_object_index);
      const auto base = obj.position_offset.cast<unsigned>();
      const auto tri = indexed::triangle(*scene, geom_gpu.source_primitive_offset + prim_id);
      p0 = indexed::position(*scene, base + tri.x);
      p1 = indexed::position(*scene, base + tri.y);
      p2 = indexed::position(*scene, base + tri.z);
    }
    $else {
      const auto tris = scene->heap->buffer<Triangle>(geom_gpu.bindless_base + 0u);
      const auto pos = scene->heap->buffer<luisa::float3>(geom_gpu.bindless_base + 1u);
      const auto tri = tris.read(prim_id);
      p0 = pos.read(tri.i0);
      p1 = pos.read(tri.i1);
      p2 = pos.read(tri.i2);
    };
  } else {
    const auto tris = scene->heap->buffer<Triangle>(geom_gpu.bindless_base + 0u);
    const auto pos = scene->heap->buffer<luisa::float3>(geom_gpu.bindless_base + 1u);
    const auto tri = tris.read(prim_id);
    p0 = pos.read(tri.i0);
    p1 = pos.read(tri.i1);
    p2 = pos.read(tri.i2);
  }
  const auto xform = [&](Float3 p) noexcept -> Float3 {
    $if(resolved.is_part) {
      const auto part_m = partition_o2w_from_rows(
          resolved.part.o2w_r0, resolved.part.o2w_r1, resolved.part.o2w_r2);
      p = (part_m * make_float4(p, 1.0f)).xyz();
    }
    $elif(inst.static_transform_applied == 0u) {
      const auto o2w = scene->accel->instance_transform(resolved.template_inst);
      p = (o2w * make_float4(p, 1.0f)).xyz();
    };
    return p;
  };
  p0 = xform(p0);
  p1 = xform(p1);
  p2 = xform(p2);
  Float3 n = safe_normalize(cross(p1 - p0, p2 - p0));
  if (scene->shader_runtime && scene->shader_runtime->objects &&
      scene->shader_runtime->objects->object_flag_buffer) {
    $if(inst.source_object_index != kInvalidId) {
      const UInt oflag =
          scene->shader_runtime->objects->object_flag_buffer->read(inst.source_object_index);
      n = select(n, -n, (oflag & static_cast<unsigned>(abi::SD_OBJECT_NEGATIVE_SCALE)) != 0u);
    };
  }
  return select(n, -n, backfacing);
}

[[nodiscard]] Float burley_root(const Float &xi) noexcept {
  Float r = select(15.0f, exp(xi * xi * 2.4f) - 1.0f, xi <= 0.9f);
  Bool active = true;
  for (std::uint32_t it = 0u; it < 10u; ++it) {
    const Float e3 = exp(-r / 3.0f);
    const Float ef = e3 * e3 * e3;
    const Float val = 1.0f - 0.25f * ef - 0.75f * e3 - xi;
    const Float deriv = 0.25f * ef + 0.25f * e3;
    const Bool upd = active & (abs(val) >= 1.0e-6f) & (deriv != 0.0f);
    r = select(r, max(r - val / max(deriv, 1.0e-20f), 0.0f), upd);
    active &= upd;
  }
  return r;
}

[[nodiscard]] Float burley_pdf(const Float &radius, const Float &dist) noexcept {
  const Bool ok = (radius > 0.0f) & (dist != 0.0f) & (dist < kBurleyTruncate * radius);
  const Float sr = max(radius, 1.0e-20f);
  const Float e3 = exp(-dist / (3.0f * sr));
  const Float ef = e3 * e3 * e3;
  return select(0.0f, (ef + e3) / (4.0f * sr * kBurleyTruncateCdf), ok);
}

[[nodiscard]] Float3 burley_profile3(const Float3 &radius, const Float &dist) noexcept {
  return make_float3(burley_pdf(radius.x, dist),
                     burley_pdf(radius.y, dist),
                     burley_pdf(radius.z, dist));
}

[[nodiscard]] Float burley_channels(const Float3 &radius) noexcept {
  return select(0.0f, 1.0f, radius.x > 0.0f) +
         select(0.0f, 1.0f, radius.y > 0.0f) +
         select(0.0f, 1.0f, radius.z > 0.0f);
}

struct BidirBeamReader {
  using Float = luisa::compute::Float;
  using UInt = luisa::compute::UInt;
  using Bool = luisa::compute::Bool;
  const Buffer<float> &buffer;
  UInt base;
  [[nodiscard]] Float load(UInt index) const noexcept { return buffer->read(base + index); }
  static UInt min(UInt a, UInt b) noexcept { return luisa::compute::min(a, b); }
  static Float max(Float a, Float b) noexcept { return luisa::compute::max(a, b); }
  static Float abs(Float x) noexcept { return luisa::compute::abs(x); }
  static Float pick(Bool c, Float a, Float b) noexcept { return select(b, a, c); }
  template<class Body>
  static void when(Bool c, Body body) noexcept { $if(c) { body(); }; }
  template<class Body>
  static void walk(UInt count, const Bool &active, Body body) noexcept {
    UInt i = 0u;
    $while((i < count) & active) { body(i); i += 1u; };
  }
  template<class Fetch>
  static UInt interval(UInt count, Float x, Fetch f) noexcept {
    UInt lo = 0u;
    UInt hi = count - 1u;
    $while(hi - lo > 1u) {
      const UInt mid = (lo + hi) / 2u;
      $if(x < f(mid)) { hi = mid; }
      $else { lo = mid; };
    };
    return lo;
  }
};

struct LocalSubsurfaceContext {
  bool can_use_local{false};
  Bool active{false};
  Bool is_partition{false};
  UInt safe_entry_inst{0u};
  UInt entry_local_inst{kInvalidId};
  UInt entry_obj{kInvalidId};
};

[[nodiscard]] LocalSubsurfaceContext prepare_local_context(
    const std::shared_ptr<SceneData> &scene,
    const UInt &entry_inst) noexcept {
  LocalSubsurfaceContext lc{};
  lc.can_use_local =
      scene->primary_to_subsurface_local_buffer.has_value() &&
      scene->traversal_object_instance_buffer.has_value();
  const Bool valid_id =
      (entry_inst != kInvalidId) & ((entry_inst & ooc_part_source_object_bit) == 0u);
  lc.active = valid_id;
  lc.is_partition = !valid_id;
  lc.safe_entry_inst = select(0u, entry_inst, valid_id);
  if (lc.can_use_local) {
    const auto table_sz = static_cast<std::uint32_t>(
        scene->primary_to_subsurface_local_host.size());
    $if(valid_id & (lc.safe_entry_inst < table_sz)) {
      lc.entry_local_inst =
          (*scene->primary_to_subsurface_local_buffer)->read(lc.safe_entry_inst);
    };
    lc.active &= (lc.entry_local_inst != kInvalidId);
  }
  const auto inst_rec = scene->instance_buffer->read(lc.safe_entry_inst);
  lc.entry_obj = select(entry_inst, inst_rec.source_object_index,
                        inst_rec.source_object_index != kInvalidId);
  return lc;
}

[[nodiscard]] Float component3(const Float3 &v, const UInt &ch) noexcept {
  return select(select(v.z, v.y, ch == 1u), v.x, ch == 0u);
}

[[nodiscard]] Float diffusion_length(const Float &alpha) noexcept {
  const Float sa = clamp(alpha, 0.2f, 0.999999f);
  return rsqrt(max(
      1.0f - pow(sa, 2.44294f - 0.0215813f * sa + 0.578637f / sa),
      1.0e-12f));
}

[[nodiscard]] Float3 distance_pdf3(const Float3 &sigma_t, const Float &dist,
                                   const Bool &hit, Float3 *trans = nullptr) noexcept {
  const Float3 t = exp(-min(sigma_t * dist, make_float3(88.0f)));
  if (trans != nullptr) {
    *trans = t;
  }
  return select(sigma_t * t, t, hit);
}

void run_burley_transport(
    const std::shared_ptr<SceneData> &scene,
    const BidirSubsurfaceRequest &req,
    const LocalSubsurfaceContext &lc,
    const Float2 &u_disk,
    const Float &u_resample,
    const UInt &lcg_seed,
    Bool &out_hit,
    UInt &out_inst,
    UInt &out_prim,
    Float2 &out_bary,
    Float3 &out_thr,
    Float3 &out_ray_o,
    Float3 &out_ray_d,
    Float &out_ray_t) noexcept {
  out_hit = false;
  $if(!lc.active) { return; };

  const auto &subsurface_accel = *scene->subsurface_accel;
  const Float ch_cnt = burley_channels(req.radius);
  Float ch_rand = u_disk.x * ch_cnt;
  Float sel_rad = 0.0f;
  Float prof_rand = 0.0f;
  Float acc_ch = 0.0f;
  Bool ch_picked = false;
  const auto consider_ch = [&](const Float &val) noexcept {
    const Bool en = val > 0.0f;
    const Float nxt = acc_ch + select(0.0f, 1.0f, en);
    const Bool choose = !ch_picked & en & (ch_rand < nxt);
    sel_rad = select(sel_rad, val, choose);
    prof_rand = select(prof_rand, ch_rand - acc_ch, choose);
    ch_picked |= choose;
    acc_ch = nxt;
  };
  consider_ch(req.radius.x);
  consider_ch(req.radius.y);
  consider_ch(req.radius.z);
  const Float scaled = burley_root(prof_rand * kBurleyTruncateCdf);
  const Float disk_r = scaled * sel_rad;
  const Float max_r = kBurleyTruncate * sel_rad;
  const Float disk_h = sqrt(max(max_r * max_r - disk_r * disk_r, 0.0f));
  $if(!ch_picked | (disk_h <= 0.0f)) { return; };

  const auto basis = core::sampling::make_orthonormals(req.entry_ng);
  Float disk_y = u_disk.y;
  const Bool tan_ax = (disk_y >= 0.5f) & (disk_y < 0.75f);
  const Bool bitan_ax = disk_y >= 0.75f;
  Float3 disk_n = select(select(req.entry_ng, basis.tangent, tan_ax), basis.bitangent, bitan_ax);
  Float3 disk_t = select(basis.tangent, req.entry_ng, tan_ax);
  Float3 disk_b = select(basis.bitangent, req.entry_ng, bitan_ax);
  Float pdf_n = select(0.5f, 0.25f, tan_ax | bitan_ax);
  Float pdf_t = select(0.25f, 0.5f, tan_ax);
  Float pdf_b = select(0.25f, 0.5f, bitan_ax);
  disk_y = select(disk_y * 2.0f, (disk_y - select(0.5f, 0.75f, bitan_ax)) * 4.0f, tan_ax | bitan_ax);

  const Float phi = kTwoPi * disk_y;
  const Float3 offset = disk_t * (disk_r * cos(phi)) + disk_b * (disk_r * sin(phi));
  const auto probe = make_ray(req.entry_p + disk_n * disk_h + offset, -disk_n, 0.0f, 2.0f * disk_h);

  luisa::compute::ArrayUInt<kBurleyMaxHits> hit_insts;
  luisa::compute::ArrayUInt<kBurleyMaxHits> hit_prims;
  luisa::compute::ArrayFloat2<kBurleyMaxHits> hit_barys;
  luisa::compute::ArrayFloat<kBurleyMaxHits> hit_dists;
  for (std::uint32_t i = 0u; i < kBurleyMaxHits; ++i) {
    hit_insts[i] = req.entry_inst;
    hit_prims[i] = req.entry_prim;
    hit_barys[i] = make_float2(0.0f);
    hit_dists[i] = 0.0f;
  }
  UInt hit_count = 0u;
  UInt lcg = core::device::lookup3::hash(lcg_seed ^ 0x68bc21ebu, req.entry_prim, req.sample_index);
  const auto add_candidate = [&](const UInt &p_inst, const UInt &p_prim,
                                 const Float2 &p_bary, const Float &t) noexcept {
    Bool dup = false;
    for (std::uint32_t i = 0u; i < kBurleyMaxHits; ++i) {
      dup |= (i < min(hit_count, kBurleyMaxHits)) & (hit_dists[i] == t);
    }
    $if(!dup) {
      hit_count += 1u;
      UInt slot = hit_count - 1u;
      $if(hit_count > kBurleyMaxHits) { slot = lcg_step_u(lcg) % hit_count; };
      store_slot(hit_insts, slot, p_inst);
      store_slot(hit_prims, slot, p_prim);
      store_slot(hit_barys, slot, p_bary);
      store_slot(hit_dists, slot, t);
    };
  };

  if (scene->indexed_quads) {
    indexed::visit_subsurface(
        *scene, probe, req.entry_inst, lc.entry_obj,
        [&](Expr<luisa::uint> primary, Expr<luisa::uint>, Expr<luisa::uint> tri,
            Expr<float> t, Expr<luisa::float2> bary) {
          add_candidate(primary, tri, bary, t);
        });
  } else if (lc.can_use_local) {
    const UInt inst_mask = 1u << (lc.entry_local_inst & 7u);
    static_cast<void>(subsurface_accel->traverse(probe, {.visibility_mask = inst_mask})
        .on_surface_candidate([&](SurfaceCandidate &c) noexcept {
          const auto h = c.hit();
          $if(h->inst == lc.entry_local_inst) {
            add_candidate(req.entry_inst, h->prim, h->bary, h->committed_ray_t);
          };
        })
        .trace());
  } else {
    static_cast<void>(subsurface_accel->traverse(probe, {.visibility_mask = ~0u})
        .on_surface_candidate([&](SurfaceCandidate &c) noexcept {
          const auto h = c.hit();
          const UInt pinst = subsurface_primary_instance(scene, h->inst);
          const auto irec = scene->instance_buffer->read(pinst);
          const UInt obj = select(pinst, irec.source_object_index,
                                  irec.source_object_index != kInvalidId);
          $if(obj == lc.entry_obj) {
            add_candidate(pinst, h->prim, h->bary, h->committed_ray_t);
          };
        })
        .trace());
  }

  const UInt eval_hits = min(hit_count, kBurleyMaxHits);
  for (std::uint32_t pass = 0u; pass + 1u < kBurleyMaxHits; ++pass) {
    for (std::uint32_t idx = 0u; idx + 1u < kBurleyMaxHits - pass; ++idx) {
      const Bool swp = (idx + 1u < eval_hits) & (hit_dists[idx] > hit_dists[idx + 1u]);
      cond_swap(hit_insts[idx], hit_insts[idx + 1u], swp);
      cond_swap(hit_prims[idx], hit_prims[idx + 1u], swp);
      cond_swap(hit_barys[idx], hit_barys[idx + 1u], swp);
      cond_swap(hit_dists[idx], hit_dists[idx + 1u], swp);
    }
  }

  luisa::compute::ArrayFloat3<kBurleyMaxHits> hit_normals;
  luisa::compute::ArrayFloat3<kBurleyMaxHits> hit_weights;
  const Float3 dp = burley_profile3(req.radius, disk_r);
  const Float disk_pdf = (dp.x + dp.y + dp.z) / max(ch_cnt, 1.0f);
  Float w_sum = 0.0f;
  for (std::uint32_t idx = 0u; idx < kBurleyMaxHits; ++idx) {
    Float3 hn = make_float3(0.0f, 0.0f, 1.0f);
    Float3 w = make_float3(0.0f);
    $if((idx < eval_hits) & (disk_pdf > 0.0f)) {
      hn = triangle_world_normal(scene, hit_insts[idx], hit_prims[idx], req.backfacing);
      const Float3 hpos = probe->origin() + probe->direction() * hit_dists[idx];
      const Float dist = length(hpos - req.entry_p);
      const Float pn = pdf_n * abs(dot(disk_n, hn));
      const Float pt = pdf_t * abs(dot(disk_t, hn));
      const Float pb = pdf_b * abs(dot(disk_b, hn));
      Float mis = pn / max(pn * pn + pt * pt + pb * pb, 1.0e-20f);
      mis *= select(1.0f, cast<float>(hit_count) / static_cast<float>(kBurleyMaxHits),
                    hit_count > kBurleyMaxHits);
      w = burley_profile3(req.radius, dist) * (mis / max(disk_pdf, 1.0e-20f));
    };
    hit_normals[idx] = hn;
    hit_weights[idx] = w;
    w_sum += (abs(w.x) + abs(w.y) + abs(w.z)) * (1.0f / 3.0f);
  }

  const Float target = u_resample * w_sum;
  Float partial = 0.0f;
  UInt sel_idx = 0u;
  Float sel_avg = 0.0f;
  Bool selected = false;
  for (std::uint32_t idx = 0u; idx < kBurleyMaxHits; ++idx) {
    const Float3 w = hit_weights[idx];
    const Float avg = (abs(w.x) + abs(w.y) + abs(w.z)) * (1.0f / 3.0f);
    const Float next = partial + avg;
    const Bool choose = !selected & (idx < eval_hits) & (target < next);
    sel_idx = select(sel_idx, static_cast<std::uint32_t>(idx), choose);
    sel_avg = select(sel_avg, avg, choose);
    selected |= choose;
    partial = next;
  }

  out_hit = selected & (w_sum > 0.0f);
  $if(out_hit) {
    const Float3 sw = load_slot(hit_weights, sel_idx);
    out_thr = sanitize_radiance(sw * (w_sum / max(sel_avg, 1.0e-20f)));
    out_inst = load_slot(hit_insts, sel_idx);
    out_prim = load_slot(hit_prims, sel_idx);
    out_bary = load_slot(hit_barys, sel_idx);
    const Float sdist = load_slot(hit_dists, sel_idx);
    const Float3 en = load_slot(hit_normals, sel_idx);
    const Float3 ep = probe->origin() + probe->direction() * sdist;
    out_ray_o = ep + 2.0f * en;
    out_ray_d = -en;
    out_ray_t = 2.0f;
  };
}

void run_random_walk_transport(
    const std::shared_ptr<SceneData> &scene,
    const BidirSubsurfaceRequest &req,
    const LocalSubsurfaceContext &lc,
    const Float2 &entry_u,
    const std::function<Float(UInt, UInt)> &step_rand,
    Bool &out_hit,
    UInt &out_inst,
    UInt &out_prim,
    Float2 &out_bary,
    Float3 &out_thr,
    Float3 &out_ray_o,
    Float3 &out_ray_d,
    Float &out_ray_t) noexcept {
  out_hit = false;
  const bool may_have_skin =
      (surface_closure_mask(*scene) &
       abi::ClosureUsage::bit(abi::CLOSURE_BSSRDF_RANDOM_WALK_SKIN_ID)) != 0ull;
  const bool may_have_legacy_or_skin =
      (surface_closure_mask(*scene) &
       (abi::ClosureUsage::bit(abi::CLOSURE_BSSRDF_RANDOM_WALK_LEGACY_ID) |
        abi::ClosureUsage::bit(abi::CLOSURE_BSSRDF_RANDOM_WALK_SKIN_ID))) != 0ull;

  const Float cosine = dot(req.bssrdf_normal, req.wi);
  const Float inv_ior = 1.0f / max(req.ior, 1.0e-4f);
  Float3 walk_dir = make_float3(0.0f, 0.0f, 1.0f);
  Bool entry_valid = false;
  if (!may_have_skin) {
    const Float3 half = shaders::bsdf::sample_ggx_visible_normal(
        req.bssrdf_normal, req.wi, req.roughness, entry_u);
    const Float cos_hi = dot(half, req.wi);
    const Float arg = 1.0f - inv_ior * inv_ior * (1.0f - cos_hi * cos_hi);
    const Float cos_t = max(sqrt(max(arg, 0.0f)), 1.0e-7f);
    walk_dir = -inv_ior * req.wi + (inv_ior * cos_hi - cos_t) * half;
    entry_valid = (cosine > 0.0f) & (dot(req.entry_ng, walk_dir) < 0.0f);
  } else {
    const Bool is_skin =
        req.method == static_cast<std::uint32_t>(SurfaceBssrdfMethod::random_walk_skin);
    const Bool diff_entry = is_skin & (entry_u.x < 0.5f);
    const Float2 diff_r = make_float2(entry_u.x * 2.0f, entry_u.y);
    const Float2 refr_r = make_float2(select(entry_u.x, 2.0f * (entry_u.x - 0.5f), is_skin), entry_u.y);
    const Float3 diff_d =
        core::sampling::sample_cosine_hemisphere(-req.bssrdf_normal, diff_r).direction;
    const Float3 half = shaders::bsdf::sample_ggx_visible_normal(
        req.bssrdf_normal, req.wi, req.roughness, refr_r);
    const Float cos_hi = dot(half, req.wi);
    const Float arg = 1.0f - inv_ior * inv_ior * (1.0f - cos_hi * cos_hi);
    const Float cos_t = max(sqrt(max(arg, 0.0f)), 1.0e-7f);
    const Float3 refr_d = -inv_ior * req.wi + (inv_ior * cos_hi - cos_t) * half;
    walk_dir = select(refr_d, diff_d, diff_entry);
    entry_valid = (diff_entry | (cosine > 0.0f)) & (dot(req.entry_ng, walk_dir) < 0.0f);
  }

  SubsurfaceRandomWalkComponent rw_comp;
  const auto mapped = rw_comp.coefficients(
      req.method, req.albedo, req.radius, req.anisotropy,
      make_float3(1.0f), may_have_legacy_or_skin);

  Bool walk_active = lc.active & entry_valid & mapped.valid;
  const Float3 guide_normal = req.entry_ns;
  const Float3 start_pos = req.entry_p;
  Float3 walk_pos = start_pos;
  Float3 walk_thr = mapped.throughput;
  Float3 sigma_t = mapped.sigma_t;
  Float3 sigma_s = mapped.sigma_s;
  Float anisotropy = req.anisotropy;
  Float guided_fraction = 1.0f - max(0.5f, pow(abs(anisotropy), 0.125f));
  const Float guide_len = diffusion_length(
      max(mapped.alpha.x, max(mapped.alpha.y, mapped.alpha.z)));
  const Float phase_log = log(max(
      (guide_len + 1.0f) / max(guide_len - 1.0f, 1.0e-7f),
      1.0f + 1.0e-6f));

  Bool have_opp = false;
  Float opp_dist = 0.0f;
  Float exit_dist = 0.0f;
  const auto &subsurface_accel = *scene->subsurface_accel;

  // Separate step 0 (entry ray excluding source primitive + opposite-interface
  // probe) from steps 1..255 so the hot inner loop has zero is_first branches
  // and uses pure hardware intersect() when subsurface_instance_count <= 8.
  const auto run_steps = [&](bool entering) noexcept {
    $for(idx, entering ? 1u : kMaxWalkSteps - 1u) {
      const UInt step = entering ? UInt{0u} : (idx + 1u);
      if (!entering) {
        $if(step == kSimilarityLevel + 1u) {
          const Float3 red_s = sigma_s * (1.0f - anisotropy);
          sigma_t = sigma_t - sigma_s + red_s;
          sigma_s = red_s;
          anisotropy = 0.0f;
          guided_fraction = 0.75f;
        };
      }

      const Float ch_u = step_rand(step, 0u);
      const Float dist_u = step_rand(step, 1u);
      const Float3 weights = abs(walk_thr * mapped.alpha);
      const Float wsum = weights.x + weights.y + weights.z;
      const Float3 ch_pdf = select(make_float3(1.0f / 3.0f), weights / max(wsum, 1.0e-30f), (1.0f - wsum) < 1.0f);
      const Bool c0 = ch_u < ch_pdf.x;
      const Bool c1 = !c0 & (ch_u < ch_pdf.x + ch_pdf.y);
      const UInt sel_ch = select(select(UInt{2u}, UInt{1u}, c1), UInt{0u}, c0);
      Float sample_sigma_t = max(component3(sigma_t, sel_ch), 1.0e-6f);

      Float bwd_frac = 0.0f;
      Float fwd_pdf_fac = 0.0f;
      Float fwd_stretch = 1.0f;
      Float bwd_pdf_fac = 0.0f;
      Float bwd_stretch = 1.0f;

      if (!entering) {
        const Float strat_u = step_rand(step, 2u);
        const Bool guided = strat_u < guided_fraction;
        Bool guide_bwd = false;
        $if(have_opp) {
          const Float prog = clamp(dot(walk_pos - start_pos, -guide_normal), 0.0f, opp_dist);
          bwd_frac = 1.0f / (1.0f + exp(clamp((opp_dist - 2.0f * prog) / guide_len, -40.0f, 40.0f)));
          guide_bwd = step_rand(step, 3u) < bwd_frac;
        };
        const Float2 sc_u = make_float2(step_rand(step, 4u), step_rand(step, 5u));
        const Float hg_cos = shaders::phase::sample_henyey_greenstein_cosine(anisotropy, sc_u.x);
        const Float3 hg_dir = shaders::phase::sample_direction(walk_dir, hg_cos, sc_u.y);
        Float g_cos = guide_len - (guide_len + 1.0f) * exp(-sc_u.x * phase_log);
        g_cos = select(g_cos, -g_cos, guide_bwd);
        const Float3 g_dir = shaders::phase::sample_direction(guide_normal, g_cos, sc_u.y);
        const Float3 next_dir = select(hg_dir, g_dir, guided);
        const Float cos_gn = select(dot(next_dir, guide_normal), g_cos, guided);
        const Float hg_pdf = max(shaders::phase::henyey_greenstein_pdf(dot(walk_dir, next_dir), anisotropy), 1.0e-12f);
        walk_dir = next_dir;
        fwd_pdf_fac = core::inverse_two_pi / max((guide_len - cos_gn) * phase_log, 1.0e-12f) / hg_pdf;
        bwd_pdf_fac = core::inverse_two_pi / max((guide_len + cos_gn) * phase_log, 1.0e-12f) / hg_pdf;
        fwd_stretch = 1.0f - cos_gn / guide_len;
        bwd_stretch = 1.0f + cos_gn / guide_len;
        sample_sigma_t = max(
            select(sample_sigma_t, sample_sigma_t * select(fwd_stretch, bwd_stretch, guide_bwd), guided),
            1.0e-6f);
      }

      const Float sampled_dist = -log(max(1.0f - dist_u, 1.0e-7f)) / sample_sigma_t;
      const Float min_sigma_t = max(min(sigma_t.x, min(sigma_t.y, sigma_t.z)), 1.0e-6f);
      const Float trace_max = entering ? max(sampled_dist, 10.0f / min_sigma_t) : sampled_dist;
      const auto qray = make_ray(walk_pos, walk_dir, 0.0f, trace_max);

      Var<CommittedHit> cand_hit{};
      UInt prim_hit_inst = kInvalidId;
      if (scene->indexed_quads) {
        indexed::trace_closest_subsurface(
            *scene, qray, req.entry_inst, lc.entry_obj, cand_hit, prim_hit_inst,
            [&](Expr<luisa::uint> primary, Expr<luisa::uint> tri) {
              return entering ? !((primary == req.entry_inst) & (tri == req.entry_prim)) : Bool{true};
            });
      } else if (lc.can_use_local) {
        const UInt inst_mask = 1u << (lc.entry_local_inst & 7u);
        if (scene->subsurface_instance_count <= 8u) {
          if (entering) {
            cand_hit = subsurface_accel->traverse(qray, {.visibility_mask = inst_mask})
                           .on_surface_candidate([&](SurfaceCandidate &c) noexcept {
                             $if(c.hit()->prim != req.entry_prim) { c.commit(); };
                           })
                           .trace();
          } else {
            const auto tri_hit = subsurface_accel->intersect(qray, {.visibility_mask = inst_mask});
            cand_hit.inst = tri_hit.inst;
            cand_hit.prim = tri_hit.prim;
            cand_hit.bary = tri_hit.bary;
            cand_hit.hit_type = select(
                static_cast<std::uint32_t>(HitType::Surface),
                static_cast<std::uint32_t>(HitType::Miss),
                tri_hit->miss());
            cand_hit.committed_ray_t = tri_hit.committed_ray_t;
          }
        } else {
          cand_hit = subsurface_accel->traverse(qray, {.visibility_mask = inst_mask})
                         .on_surface_candidate([&](SurfaceCandidate &c) noexcept {
                           const auto cv = c.hit();
                           const Bool ok = entering
                                               ? ((cv->inst == lc.entry_local_inst) & (cv->prim != req.entry_prim))
                                               : (cv->inst == lc.entry_local_inst);
                           $if(ok) { c.commit(); };
                         })
                         .trace();
        }
        prim_hit_inst = req.entry_inst;
      } else {
        cand_hit = subsurface_accel->traverse(qray, {.visibility_mask = ~0u})
                       .on_surface_candidate([&](SurfaceCandidate &c) noexcept {
                         const auto cv = c.hit();
                         const UInt pinst = subsurface_primary_instance(scene, cv->inst);
                         const auto inst = scene->instance_buffer->read(pinst);
                         const UInt obj = select(pinst, inst.source_object_index,
                                                 inst.source_object_index != kInvalidId);
                         const Bool ok = entering
                                             ? ((obj == lc.entry_obj) & !((pinst == req.entry_inst) & (cv->prim == req.entry_prim)))
                                             : (obj == lc.entry_obj);
                         $if(ok) { c.commit(); };
                       })
                       .trace();
        $if(!cand_hit->miss()) {
          prim_hit_inst = subsurface_primary_instance(scene, cand_hit->inst);
        };
      }

      const Bool q_hit = !cand_hit->miss();
      const Float q_dist = select(trace_max, cand_hit->committed_ray_t, q_hit);
      if (entering) {
        $if(q_hit) {
          have_opp = true;
          opp_dist = dot(walk_pos + q_dist * walk_dir - start_pos, -guide_normal);
        };
      }
      const Bool step_hit = entering ? (q_hit & (q_dist < sampled_dist)) : q_hit;
      const Float dist = select(sampled_dist, q_dist, step_hit);
      walk_pos += dist * walk_dir;

      Float3 trans = make_float3(1.0f);
      Float3 pdf = distance_pdf3(sigma_t, dist, step_hit, &trans);
      if (!entering) {
        Float3 g_pdf = distance_pdf3(fwd_stretch * sigma_t, dist, step_hit);
        $if(have_opp) {
          g_pdf = lerp(g_pdf * fwd_pdf_fac,
                       distance_pdf3(bwd_stretch * sigma_t, dist, step_hit) * bwd_pdf_fac,
                       bwd_frac);
        }
        $else { g_pdf *= fwd_pdf_fac; };
        pdf = lerp(pdf, g_pdf, guided_fraction);
      }
      const Float3 num = select(sigma_s * trans, trans, step_hit);
      const Float denom = max(dot(ch_pdf, pdf), 1.0e-30f);
      walk_thr = select(make_float3(0.0f), walk_thr * (num / denom), is_finite3(num));

      $if(step_hit) {
        out_hit = (prim_hit_inst != kInvalidId) & (cand_hit->prim != kInvalidId) &
                  is_finite3(walk_thr) & !is_black(walk_thr);
        exit_dist = q_dist;
        out_inst = prim_hit_inst;
        out_prim = cand_hit->prim;
        out_bary = cand_hit->bary;
        out_thr = max(walk_thr, make_float3(0.0f));
        out_ray_o = walk_pos + walk_dir * (2.0f * max(exit_dist, 1.0e-4f));
        out_ray_d = -walk_dir;
        out_ray_t = max(exit_dist, 1.0e-4f);
        if (entering) { walk_active = false; }
        $break;
      };
      $if(max_component(walk_thr) < kWalkThroughputEps) {
        if (entering) { walk_active = false; }
        $break;
      };
    };
  };
  $if(walk_active) { run_steps(true); };
  $if(walk_active) { run_steps(false); };
}

void run_beam_transport(
    const std::shared_ptr<SceneData> &scene,
    const BidirSubsurfaceRequest &req,
    const LocalSubsurfaceContext &lc,
    const Float2 &u,
    const UInt &lcg_seed,
    Bool &out_hit,
    UInt &out_inst,
    UInt &out_prim,
    Float2 &out_bary,
    Float3 &out_thr,
    Float3 &out_ray_o,
    Float3 &out_ray_d,
    Float &out_ray_t) noexcept {
  out_hit = false;
  $if(lc.is_partition | (req.diffusion_table == 0u) | (req.entry_inst == kInvalidId)) { return; };

  const BidirBeamReader reader{
      scene->bsdf_lut_buffer, cc::bsdf_lut::total_size + req.diffusion_table - 1u};
  const subsurface::BeamDiffusion<BidirBeamReader> model{reader};
  const Bool invert = reader.load(unsigned(beam::from_reflectance)) > 0.f;
  Float3 rho = make_float3(0.f);
  Float3 sigma = make_float3(0.f);
  for (int i = 0; i < 3; ++i) {
    const Float x = max(req.albedo[i], 0.f);
    const Float y = max(req.radius[i], 0.f);
    const Float tot = select(x + y, select(0.f, 1.f / max(y, 1.e-30f), y > 0.f), invert);
    const Float alb = select(y / max(tot, 1.e-30f), model.albedo(min(1.f, x)), invert);
    rho[i] = alb;
    sigma[i] = tot;
  }
  const Float c = min(u.x * 3.f, 3.f - 0x1p-22f);
  const UInt ch = cast<luisa::uint>(c);
  const Float albedo = component3(rho, ch);
  const Float extinction = component3(sigma, ch);
  const Float radial_q = c - cast<float>(ch);
  const auto sampled = model.sample_with_bound(albedo, extinction, radial_q, .999f);
  const Float radius = sampled.radius;
  const Float bound = sampled.bound;
  $if((radius < bound) & (radius >= 0.f)) {
    const auto basis = core::sampling::make_orthonormals(req.bssrdf_normal);
    const Float3 n = req.bssrdf_normal;
    const Float3 t = basis.tangent;
    const Float3 b = basis.bitangent;
    const Bool first = u.y < .25f;
    const Bool second = (!first) & (u.y < .5f);
    const Float3 x = select(select(t, n, first), b, second);
    const Float3 y = select(select(b, t, first), n, second);
    const Float3 z = select(select(n, b, first), t, second);
    const Float a = select((u.y - .5f) * 2.f, select(4.f * u.y, 4.f * u.y - 1.f, second), u.y < .5f);
    const Float phi = a * kTwoPi;
    const Float half_len = sqrt(max(bound * bound - radius * radius, 0.f));
    const Float3 start = req.entry_p + radius * (cos(phi) * x + sin(phi) * y) - half_len * z;
    const auto probe = make_ray(start, z, 0.f, 2.f * half_len);

    const auto mat_id_of = [&](const UInt &pinst, const UInt &ptri) noexcept {
      const auto r = resolve_bidir_instance(scene, pinst);
      const auto ig = scene->instance_buffer->read(r.template_inst);
      const auto gg = scene->geometry_buffer->read(ig.geometry_index);
      const UInt slot = primitive_material_slot(scene, gg, ptri);
      return bind_primitive(scene, r.template_inst, ig, gg, slot, Bool{false}).binding;
    };
    const auto entry_mat = mat_id_of(req.entry_inst, req.entry_prim);

    UInt hit_cnt = 0u;
    UInt best_inst = req.entry_inst;
    UInt best_prim = 0u;
    Float2 best_bary = make_float2(0.f);
    Float best_dist = 0.f;
    UInt state = core::device::lookup3::hash(lcg_seed ^ 0x68bc21ebu, req.entry_prim, req.sample_index);
    const auto consider = [&](const UInt &pinst, const UInt &tri,
                              const Float &d, const Float2 &bary) noexcept {
      const auto cand = mat_id_of(pinst, tri);
      const Bool eq = select(cand.source_shader_index == entry_mat.source_shader_index,
                             cand.material_identity == entry_mat.material_identity,
                             entry_mat.material_identity != ~0u);
      $if(eq) {
        hit_cnt += 1u;
        const Float ru = cast<float>(lcg_step_u(state) >> 8u) * 0x1p-24f;
        $if(ru * cast<float>(hit_cnt) < 1.f) {
          best_inst = pinst;
          best_prim = tri;
          best_dist = d;
          best_bary = bary;
        };
      };
    };
    const auto surface_cb = [&](SurfaceCandidate &cand) noexcept {
      const auto h = cand.hit();
      consider(subsurface_primary_instance(scene, h->inst), h->prim, h->committed_ray_t, h->bary);
    };
    const auto &subsurface_accel = *scene->subsurface_accel;
    if (scene->indexed_quads) {
      const auto proc_cb = [&](ProceduralCandidate &cand) noexcept {
        const auto h = cand.hit();
        const UInt pinst = subsurface_primary_instance(scene, h->inst);
        const UInt base = scene->instance_buffer->read(pinst).source_primitive_offset;
        indexed::visit_block(
            *scene, cand.object_ray(), base, h->prim,
            [&](Expr<luisa::uint> tri, Expr<float> t, Expr<luisa::float2> bary, Bool &) {
              consider(pinst, tri, t, bary);
            });
      };
      static_cast<void>(subsurface_accel->traverse(probe, {.visibility_mask = ~0u})
          .on_surface_candidate(surface_cb).on_procedural_candidate(proc_cb).trace());
    } else {
      static_cast<void>(subsurface_accel->traverse(probe, {.visibility_mask = ~0u})
          .on_surface_candidate(surface_cb).trace());
    }
    $if(hit_cnt != 0u) {
      const Float3 hn = triangle_world_normal(scene, best_inst, best_prim, Bool{false});
      const Float3 point = start + z * best_dist;
      const Float3 delta = point - req.entry_p;
      const Float d = length(delta);
      const Float dt = dot(t, delta);
      const Float db = dot(b, delta);
      const Float dn = dot(n, delta);
      const Float rt = sqrt(db * db + dn * dn);
      const Float rb = sqrt(dt * dt + dn * dn);
      const Float rn = sqrt(dt * dt + db * db);
      const Float pt = .25f * abs(dot(t, hn));
      const Float pb = .25f * abs(dot(b, hn));
      const Float pn = .5f * abs(dot(n, hn));
      Float3 f = make_float3(0.f);
      Float3 pdf = make_float3(0.f);
      for (int i = 0; i < 3; ++i) {
        const auto rc = model.prepare_rho(rho[i]);
        const Float si = sigma[i];
        f[i] = model.eval_prepared(rc, si, d).value;
        pdf[i] = pt * model.eval_prepared(rc, si, rt).pdf +
                 pb * model.eval_prepared(rc, si, rb).pdf +
                 pn * model.eval_prepared(rc, si, rn).pdf;
      }
      const Float density = (pdf.x + pdf.y + pdf.z) * (1.f / 3.f);
      $if((density > 0.f) & !is_black(f)) {
        out_hit = true;
        out_inst = best_inst;
        out_prim = best_prim;
        out_bary = best_bary;
        out_thr = sanitize_radiance(f * (cast<float>(hit_cnt) / density));
        out_ray_o = point + 2.f * hn;
        out_ray_d = -hn;
        out_ray_t = 2.f;
      };
    };
  };
}

} // namespace

bool bidir_scene_has_subsurface(const SceneData &scene) noexcept {
  if (!scene.subsurface_accel.has_value()) {
    return false;
  }
  if (!scene.shader_runtime) {
    return true;
  }
  return (scene.shader_runtime->kernel_features & shaders::kernel_feature_subsurface) != 0u;
}

bool bidir_scene_has_classic_bssrdf(const SceneData &scene) noexcept {
  if (!bidir_scene_has_subsurface(scene)) {
    return false;
  }
  constexpr auto classic =
      abi::ClosureUsage::bit(abi::CLOSURE_BSSRDF_BURLEY_ID) |
      abi::ClosureUsage::bit(abi::CLOSURE_BSSRDF_RANDOM_WALK_ID) |
      abi::ClosureUsage::bit(abi::CLOSURE_BSSRDF_RANDOM_WALK_LEGACY_ID) |
      abi::ClosureUsage::bit(abi::CLOSURE_BSSRDF_RANDOM_WALK_SKIN_ID);
  return (surface_closure_mask(scene) & classic) != 0ull;
}

bool bidir_scene_has_burley_bssrdf(const SceneData &scene) noexcept {
  return bidir_scene_has_subsurface(scene) &&
         (surface_closure_mask(scene) &
          abi::ClosureUsage::bit(abi::CLOSURE_BSSRDF_BURLEY_ID)) != 0ull;
}

bool bidir_scene_has_beam_subsurface(const SceneData &scene) noexcept {
  return bidir_scene_has_subsurface(scene) &&
         (surface_closure_mask(scene) &
          abi::ClosureUsage::bit(abi::CLOSURE_BSDF_SCATTERING_SUBSURFACE_ID)) != 0ull;
}

bool bidir_scene_may_have_bssrdf_bump(const SceneData &scene) noexcept {
  if (!bidir_scene_has_subsurface(scene) || !scene.shader_runtime) {
    return false;
  }
  const auto &meta = scene.shader_runtime->compilation.shader_metadata;
  return std::any_of(meta.begin(), meta.end(),
                     [](const auto &m) noexcept { return m.has_bssrdf_bump; });
}

Bool bidir_pool_has_bssrdf(
    const SceneData &scene, const shaders::ClosurePool &pool) noexcept {
  if (!bidir_scene_has_subsurface(scene)) {
    return Bool{false};
  }
  const bool has_classic = bidir_scene_has_classic_bssrdf(scene);
  const bool has_beam = bidir_scene_has_beam_subsurface(scene);
  Bool found = false;
  UInt i = 0u;
  $while(i < pool.count()) {
    const auto c = pool.common(i);
    $if(c.sample_weight > 0.0f) {
      if (has_classic) {
        found |= cc::is_bssrdf(c.type);
      }
      if (has_beam) {
        found |= (c.type == cc::type_scattering_subsurface);
      }
    };
    i += 1u;
  };
  return found;
}

Float bidir_pool_bsdf_selection_prob(
    const SceneData &scene,
    const shaders::ShaderData &sd,
    const shaders::ClosurePool &pool) noexcept {
  if (!bidir_scene_has_subsurface(scene)) {
    return Float{1.0f};
  }
  const bool has_beam = bidir_scene_has_beam_subsurface(scene);
  Float sw_bsdf = 0.0f;
  Float sw_sss = 0.0f;
  UInt i = 0u;
  $while(i < pool.count()) {
    const auto c = pool.common(i);
    $if(cc::is_bsdf_or_bssrdf(c.type) & (c.sample_weight > 0.0f)) {
      if (has_beam) {
        $if(c.type == cc::type_scattering_subsurface) {
          const auto p = pool.scattering(i);
          const Float cos_i = dot(sd.wi, c.N);
          const Float eta = shaders::bsdf::SurfaceScattering<shaders::bsdf::DeviceScatteringOps>::facing_eta(cos_i, p.ior);
          const Float f_r = shaders::bsdf::SurfaceScattering<shaders::bsdf::DeviceScatteringOps>::dielectric(abs(cos_i), eta);
          sw_bsdf += c.sample_weight * f_r;
          sw_sss += c.sample_weight * max(1.0f - f_r, 0.0f);
        }
        $elif(cc::is_bsdf(c.type)) {
          sw_bsdf += c.sample_weight;
        }
        $else {
          sw_sss += c.sample_weight;
        };
      } else {
        $if(cc::is_bsdf(c.type)) {
          sw_bsdf += c.sample_weight;
        }
        $else {
          sw_sss += c.sample_weight;
        };
      }
    };
    i += 1u;
  };
  const Float tot = sw_bsdf + sw_sss;
  return select(1.0f, sw_bsdf / max(tot, 1.0e-30f), tot > 0.0f);
}

BidirSubsurfaceRequest bidir_extract_picked_subsurface(
    const SceneData &scene,
    const shaders::ShaderData &sd,
    const shaders::ClosurePool &pool,
    const shaders::bsdf::ClosurePick &pick,
    const Float3 &entry_p,
    const Float3 &entry_ng,
    const Float3 &entry_ns,
    const Float3 &wi,
    const UInt &entry_inst,
    const UInt &entry_prim,
    const Bool &backfacing,
    const UInt2 &history_bits,
    const UInt &rng_hash,
    const UInt &sample_index) noexcept {
  BidirSubsurfaceRequest req{};
  if (!bidir_scene_has_subsurface(scene)) {
    return req;
  }
  $if(pick.index < pool.count()) {
    const auto sc = pool.common(pick.index);
    Bool selected = false;
    Float entry_scale = 1.0f;
    UInt method = static_cast<std::uint32_t>(SurfaceBssrdfMethod::random_walk);
    UInt table = 0u;
    Float3 albedo = make_float3(0.0f);
    Float3 radius = make_float3(0.0f);
    Float ior = 1.4f;
    Float roughness = 0.0f;
    Float anisotropy = 0.0f;

    $if(sc.sample_weight > 0.0f) {
      if (bidir_scene_has_beam_subsurface(scene)) {
        $if(sc.type == cc::type_scattering_subsurface) {
          const auto params = pool.scattering(pick.index);
          constexpr auto beam_mask = cc::ClosureTypeMask{1u} << cc::type_scattering_subsurface;
          const auto entry = shaders::bsdf::scattering_sample(sd, sc, params, pick.random, beam_mask, physical_radiance);
          selected = (entry.pdf > 0.0f) & ((entry.label & cc::label_transmit) != 0u);
          entry_scale = entry.value.x / max(entry.pdf, 1.0e-30f);
          method = static_cast<std::uint32_t>(SurfaceBssrdfMethod::beam_diffusion);
          table = params.optical_table;
          albedo = params.primary;
          radius = params.secondary;
          ior = params.ior;
        };
      }
      if (bidir_scene_has_classic_bssrdf(scene)) {
        $if(cc::is_bssrdf(sc.type)) {
          const auto bssrdf = pool.bssrdf(pick.index);
          $switch(sc.type) {
            $case(cc::type_bssrdf_burley) {
              method = static_cast<std::uint32_t>(SurfaceBssrdfMethod::burley);
            };
            $case(cc::type_bssrdf_random_walk_legacy) {
              method = static_cast<std::uint32_t>(SurfaceBssrdfMethod::random_walk_legacy);
            };
            $case(cc::type_bssrdf_random_walk_skin) {
              method = static_cast<std::uint32_t>(SurfaceBssrdfMethod::random_walk_skin);
            };
            $default {};
          };
          radius = bssrdf.param.radius;
          albedo = bssrdf.param.albedo;
          ior = max(bssrdf.param.ior, 1.0e-4f);
          roughness = bssrdf.param.alpha;
          anisotropy = bssrdf.param.anisotropy;
          selected = true;
        };
      }
    };

    $if(selected) {
      const Float3 bssrdf_w = sanitize_radiance(shaders::bsdf::bssrdf_sample_weight(sd, pick.index) * entry_scale);
      $if(!is_black(bssrdf_w)) {
        req.active = true;
        req.entry_p = entry_p;
        req.entry_ng = entry_ng;
        req.entry_ns = entry_ns;
        req.wi = wi;
        req.entry_inst = entry_inst;
        req.entry_prim = entry_prim;
        req.backfacing = backfacing;
        req.entry_weight = bssrdf_w;
        req.albedo = albedo;
        req.radius = radius;
        req.bssrdf_normal = safe_normalize(sc.N, entry_ns);
        req.ior = ior;
        req.roughness = roughness;
        req.anisotropy = anisotropy;
        req.method = method;
        req.diffusion_table = table;
        req.history_bits = history_bits;
        req.rng_hash = rng_hash;
        req.sample_index = sample_index;
      };
    };
  };
  return req;
}

Var<BidirBsdfSample> bidir_bsdf_sample_picked(
    const BidirSurfaceContext &ctx,
    shaders::ShaderData &sd,
    const shaders::ClosurePool &pool,
    const shaders::bsdf::ClosurePick &pick,
    BsdfTransport transport,
    const shaders::TransformState *transforms) noexcept {
  Var<BidirBsdfSample> out{};
  out.valid = false;
  out.eta = 1.0f;
  $if(pick.index < pool.count()) {
    const auto type = pool.closure_type(pick.index);
    $if(cc::is_bsdf(type) & (pool.closure_sample_weight(pick.index) > 0.0f)) {
      if (ctx.scene && bidir_scene_may_have_ray_portal(*ctx.scene)) {
        $if(type == cc::type_ray_portal) {
          integrators::transport::surface::RayPortalState portal{};
          portal.P = sd.P;
          portal.D = -sd.wi;
          portal.tmin = 0.0f;
          portal.tmax = kInfDist;
          portal.dP = sd.dP;
          portal.throughput = make_float3(1.0f);
          portal.isect_object = sd.object;
          portal.path = integrators::transport::state::initial_state();
          const Float4x4 w2o =
              transforms != nullptr ? transforms->fetch_world_to_object() : make_float4x4(1.0f);
          const integrators::transport::state::Limits unbounded{
              .maximum = 0xffu, .maximum_diffuse = 0xffu, .maximum_glossy = 0xffu,
              .maximum_transmission = 0xffu, .maximum_transparent = 0xffffu,
              .surface_reflection_limit = 0u};
          const UInt label = integrators::transport::surface::continue_ray_portal(
              ctx.kg, sd, pick.index, w2o, portal, unbounded);
          $if(((label & cc::label_ray_portal) != 0u) &
              is_finite3(portal.throughput) & !is_zero_radiance(portal.throughput, true)) {
            Float sum_sw = 0.0f;
            UInt si = 0u;
            $while(si < pool.count()) {
              const auto sj = pool.common(si);
              $if(cc::is_bsdf_or_bssrdf(sj.type)) { sum_sw += sj.sample_weight; };
              si += 1u;
            };
            out.wo = safe_normalize(portal.D);
            out.portal_p = portal.P;
            out.weight = portal.throughput;
            out.pdf_w = select(
                1.0f, pool.closure_sample_weight(pick.index) / max(sum_sw, 1.0e-30f),
                sum_sw > 0.0f);
            out.eta = 1.0f;
            out.roughness_sq = 0.0f;
            out.label = label;
            out.is_delta = true;
            out.is_transmit = true;
            out.is_portal = true;
            out.portal_teleported = (portal.isect_object == ~0u);
            out.valid = true;
          };
        }
        $else {
          const auto s = shaders::bsdf::sample_selected_closure(
              ctx.kg, sd, pick,
              ctx.closure_types & ctx.kg.closure_usage().surface_closure_mask,
              transport);
          const auto &ev = s.evaluation;
          const Bool beam_enter =
              (type == cc::type_scattering_subsurface) &
              ((s.label & cc::label_transmit) != 0u);
          $if((ev.pdf > 0.0f) & !beam_enter) {
            const Float3 w = ev.sum / ev.pdf;
            $if(is_finite3(w) & !is_zero_radiance(w, true)) {
              const Bool is_delta =
                  (s.label & (cc::label_singular | cc::label_transparent)) != 0u;
              out.wo = safe_normalize(s.wo);
              out.weight = w;
              out.pdf_w = transport.uses_reduced_radiance()
                              ? select(ev.pdf, ev.pdf * 1.0e-6f, is_delta)
                              : ev.pdf;
              out.eta = select(1.0f, s.eta, abs(s.eta) > 1.0e-6f);
              out.roughness_sq = max(ev.average_roughness_squared, 0.0f);
              out.label = s.label;
              out.is_delta = is_delta;
              out.is_transmit = (s.label & cc::label_transmit) != 0u;
              out.valid = true;
            };
          };
        };
      } else {
        const auto s = shaders::bsdf::sample_selected_closure(
            ctx.kg, sd, pick,
            ctx.closure_types & ctx.kg.closure_usage().surface_closure_mask,
            transport);
        const auto &ev = s.evaluation;
        const Bool beam_enter =
            (type == cc::type_scattering_subsurface) &
            ((s.label & cc::label_transmit) != 0u);
        $if((ev.pdf > 0.0f) & !beam_enter) {
          const Float3 w = ev.sum / ev.pdf;
          $if(is_finite3(w) & !is_black(w)) {
            const Bool is_delta =
                (s.label & (cc::label_singular | cc::label_transparent)) != 0u;
            out.wo = safe_normalize(s.wo);
            out.weight = max(w, make_float3(0.0f));
            out.pdf_w = transport.uses_reduced_radiance()
                            ? select(ev.pdf, ev.pdf * 1.0e-6f, is_delta)
                            : ev.pdf;
            out.eta = select(1.0f, s.eta, abs(s.eta) > 1.0e-6f);
            out.roughness_sq = max(ev.average_roughness_squared, 0.0f);
            out.label = s.label;
            out.is_delta = is_delta;
            out.is_transmit = (s.label & cc::label_transmit) != 0u;
            out.valid = true;
          };
        };
      }
    };
  };
  return out;
}

BidirSubsurfaceRawExit bidir_trace_subsurface_transport(
    const std::shared_ptr<SceneData> &scene,
    const BidirSubsurfaceRequest &req,
    const Float2 &u_entry_or_disk,
    const Float &u_resample,
    const UInt &lcg_seed,
    const std::function<Float(UInt, UInt)> &step_rand) noexcept {
  BidirSubsurfaceRawExit raw{};
  if (!bidir_scene_has_subsurface(*scene)) {
    return raw;
  }

  const auto lc = prepare_local_context(scene, req.entry_inst);
  const bool has_beam = bidir_scene_has_beam_subsurface(*scene);
  const bool has_burley = bidir_scene_has_burley_bssrdf(*scene);
  const bool has_classic = bidir_scene_has_classic_bssrdf(*scene);

  if (has_beam) {
    $if(req.method == static_cast<std::uint32_t>(SurfaceBssrdfMethod::beam_diffusion)) {
      run_beam_transport(scene, req, lc, u_entry_or_disk, lcg_seed,
                         raw.hit, raw.inst, raw.prim, raw.bary, raw.thr,
                         raw.ray_o, raw.ray_d, raw.ray_t);
    }
    $else {
      if (has_burley) {
        $if(req.method == static_cast<std::uint32_t>(SurfaceBssrdfMethod::burley)) {
          run_burley_transport(scene, req, lc, u_entry_or_disk, u_resample, lcg_seed,
                               raw.hit, raw.inst, raw.prim, raw.bary, raw.thr,
                               raw.ray_o, raw.ray_d, raw.ray_t);
        }
        $else {
          run_random_walk_transport(scene, req, lc, u_entry_or_disk, step_rand,
                                    raw.hit, raw.inst, raw.prim, raw.bary, raw.thr,
                                    raw.ray_o, raw.ray_d, raw.ray_t);
        };
      } else if (has_classic) {
        run_random_walk_transport(scene, req, lc, u_entry_or_disk, step_rand,
                                  raw.hit, raw.inst, raw.prim, raw.bary, raw.thr,
                                  raw.ray_o, raw.ray_d, raw.ray_t);
      }
    };
  } else if (has_burley) {
    $if(req.method == static_cast<std::uint32_t>(SurfaceBssrdfMethod::burley)) {
      run_burley_transport(scene, req, lc, u_entry_or_disk, u_resample, lcg_seed,
                           raw.hit, raw.inst, raw.prim, raw.bary, raw.thr,
                           raw.ray_o, raw.ray_d, raw.ray_t);
    }
    $else {
      run_random_walk_transport(scene, req, lc, u_entry_or_disk, step_rand,
                                raw.hit, raw.inst, raw.prim, raw.bary, raw.thr,
                                raw.ray_o, raw.ray_d, raw.ray_t);
    };
  } else if (has_classic) {
    run_random_walk_transport(scene, req, lc, u_entry_or_disk, step_rand,
                              raw.hit, raw.inst, raw.prim, raw.bary, raw.thr,
                              raw.ray_o, raw.ray_d, raw.ray_t);
  }
  return raw;
}

BidirSubsurfaceExit bidir_finalize_subsurface_exit(
    const std::shared_ptr<SceneData> &scene,
    const BidirSurfaceContext &surf_ctx,
    const Var<RenderKernelParameters> &params,
    const BidirSubsurfaceRawExit &raw,
    const UInt2 &history_bits,
    const UInt &rng_hash,
    const UInt &sample_index,
    const UInt &diffusion_table) noexcept {
  BidirSubsurfaceExit out{};
  if (!bidir_scene_has_subsurface(*scene)) {
    return out;
  }
  $if(raw.hit) {
    const auto resolved = resolve_bidir_instance(scene, raw.inst);
    const auto exit_ray = make_ray(raw.ray_o, raw.ray_d, 0.0f, raw.ray_t);
    const UInt exit_lcg = bidir_shader_lcg_state(
        rng_hash, SurfaceHistory{history_bits}.subsurface_exit().rng_offset(),
        sample_index);
    const Float exit_dP = bidir_projected_footprint_dP(surf_ctx.projection, params, raw.ray_o);
    shaders::TriangleVertices verts{};
    shaders::TriangleNormals norms{};
    Var<InstanceGpu> inst_gpu{};
    auto setup = setup_ray_shader_data(
        scene, surf_ctx.kg, exit_ray, resolved.template_inst, raw.prim, raw.bary,
        raw.ray_t, exit_dP, 0.0f, kBidirDefaultRayTime, exit_lcg, params,
        &inst_gpu, &verts, &norms,
        surf_ctx.active_partition_hit ? &*surf_ctx.active_partition_hit : nullptr);
    const auto &sd = setup.shader_data;
    const Bool back = (sd.flag & static_cast<unsigned>(abi::SD_BACKFACING)) != 0u;
    const auto dg = bidir_build_diff_geom(sd, setup.transforms, verts, norms, back);
    out.valid = true;
    out.p = dg.p;
    out.ng = dg.ng;
    out.ns = dg.ns;
    out.normal = dg.ns;
    out.walk_dir = -raw.ray_d;
    out.walk_throughput = raw.thr;
    out.inst = raw.inst;
    out.prim = raw.prim;
    out.bary = raw.bary;
    out.smooth = dg.smooth;
    out.bump_map_correction = (sd.flag & shaders::shader_data_use_bump_map_correction) != 0u;
    out.diffusion_table = diffusion_table;

    if (bidir_scene_may_have_bssrdf_bump(*scene)) {
      $if((sd.flag & static_cast<unsigned>(abi::SD_HAS_BSSRDF_BUMP)) != 0u) {
        const auto exit_hist = SurfaceHistory{history_bits}.subsurface_exit();
        const BidirSurfaceEvalInput bump_eval{
            .ray_dP = exit_dP,
            .ray_dD = 0.0f,
            .has_ray_differentials = true,
            .dP_is_at_hit = true,
            .ray_time = kBidirDefaultRayTime,
            .lcg_state = exit_lcg,
            .has_explicit_lcg = true,
            .record_lod_telemetry = false,
        };
        visit_surface_hit(
            scene, surf_ctx, params, exit_ray, raw.inst, raw.prim, raw.bary,
            raw.ray_t, exit_hist,
            [&](shaders::ShaderData &, const shaders::ClosurePool &pool,
                const shaders::TransformState &, const shaders::TriangleVertices &,
                const shaders::TriangleNormals &, Bool) noexcept {
              Float3 sum = make_float3(0.0f);
              UInt idx = 0u;
              $while(idx < pool.count()) {
                const auto c = pool.common(idx);
                $if(cc::is_bssrdf(c.type) | (c.type == cc::type_scattering_subsurface)) {
                  sum += c.N * abs((c.weight.x + c.weight.y + c.weight.z) * (1.0f / 3.0f));
                };
                idx += 1u;
              };
              $if(any(sum != make_float3(0.0f))) {
                out.normal = safe_normalize(sum, dg.ns);
              };
            },
            bump_eval);
      };
    }
  };
  return out;
}

BidirSubsurfaceExit bidir_run_subsurface_transport(
    const std::shared_ptr<SceneData> &scene,
    const BidirSurfaceContext &surf_ctx,
    const Var<RenderKernelParameters> &params,
    const BidirSubsurfaceRequest &req,
    const Float2 &u_entry_or_disk,
    const Float &u_resample,
    const UInt &lcg_seed,
    const std::function<Float(UInt, UInt)> &step_rand) noexcept {
  const auto raw = bidir_trace_subsurface_transport(
      scene, req, u_entry_or_disk, u_resample, lcg_seed, step_rand);
  return bidir_finalize_subsurface_exit(
      scene, surf_ctx, params, raw, req.history_bits, req.rng_hash,
      req.sample_index, req.diffusion_table);
}

namespace {

[[nodiscard]] constexpr cc::ClosureTypeMask exit_closure_mask(
    const SceneData *scene) noexcept {
  auto m = cc::ClosureTypeMask{1u} << cc::type_diffuse;
  if (scene != nullptr && bidir_scene_has_beam_subsurface(*scene)) {
    m |= cc::ClosureTypeMask{1u} << cc::type_scattering_fresnel_exit;
  }
  return m;
}

[[nodiscard]] shaders::ShaderData make_exit_shader_data(
    const Float3 &exit_p,
    const Float3 &exit_ng,
    const Float3 &exit_ns,
    const Bool &bump_map_correction,
    const Float3 &wi,
    shaders::ClosurePool &pool) noexcept {
  const Float3 ng_n = safe_normalize(exit_ng);
  const Float3 ns_n = safe_normalize(exit_ns, ng_n);
  return shaders::ShaderData{
      exit_p,
      ns_n,
      ng_n,
      safe_normalize(wi),
      UInt{shaders::primitive_triangle},
      UInt{0u},
      select(0u, shaders::shader_data_use_bump_map_correction, bump_map_correction),
      UInt{0u},
      UInt{0u},
      Float{0.0f},
      Float{0.0f},
      UInt{0u},
      Float{kBidirDefaultRayTime},
      Float{1.0f},
      Float{0.0f},
      Float{0.0f},
      Float{0.0f},
      Float{0.0f},
      Float{0.0f},
      Float{0.0f},
      make_float3(0.0f),
      make_float3(0.0f),
      luisa::make_float4x4(1.0f),
      luisa::make_float4x4(1.0f),
      UInt{0u},
      &pool};
}

void setup_exit_shader_data(
    const BidirSurfaceContext &ctx,
    shaders::ShaderData &sd,
    shaders::ClosurePool &pool,
    const Float3 &exit_normal,
    const UInt &diffusion_table) noexcept {
  if (ctx.scene && bidir_scene_has_beam_subsurface(*ctx.scene)) {
    $if(diffusion_table != 0u) {
      const auto a = pool.allocate(cc::type_bssrdf_random_walk, make_float3(1.0f));
      $if(a.valid) {
        pool.set_normal(a.index, safe_normalize(exit_normal, sd.N));
        sd.flag |= static_cast<unsigned>(abi::SD_HAS_BSSRDF_BUMP);
      };
      shaders::detail::subsurface_shader_data_setup(sd, &ctx.kg, diffusion_table);
    }
    $else {
      shaders::detail::diffuse_setup(sd, safe_normalize(exit_normal, sd.N), make_float3(1.0f));
    };
  } else {
    shaders::detail::diffuse_setup(sd, safe_normalize(exit_normal, sd.N), make_float3(1.0f));
  }
}

} // namespace

Var<BidirBsdfEval> bidir_eval_subsurface_exit(
    const BidirSurfaceContext &ctx,
    const Float3 &exit_p,
    const Float3 &exit_ng,
    const Float3 &exit_ns,
    const Float3 &exit_normal,
    const Bool &bump_map_correction,
    const UInt &diffusion_table,
    const Float3 &wi,
    const Float3 &wo,
    BsdfTransport transport,
    UInt light_shader_flags,
    UInt light_object) noexcept {
  Var<BidirBsdfEval> out{};
  out.f_cos = make_float3(0.0f);
  out.diffuse_f_cos = make_float3(0.0f);
  out.glossy_f_cos = make_float3(0.0f);
  out.pdf_w = 0.0f;
  shaders::ClosurePool exit_pool{2u, ctx.pool_opts};
  shaders::ShaderData sd = make_exit_shader_data(
      exit_p, exit_ng, exit_ns, bump_map_correction, wi, exit_pool);
  setup_exit_shader_data(ctx, sd, exit_pool, exit_normal, diffusion_table);
  const auto ev = shaders::bsdf::evaluate_mixture(
      ctx.kg, sd, safe_normalize(wo),
      light_shader_flags | UInt{shaders::shader_use_mis},
      exit_closure_mask(ctx.scene.get()), transport);
  Float3 sum = ev.sum;
  Float3 diff = ev.diffuse;
  Float3 glos = ev.glossy;
  if (ctx.scene && ctx.scene->light_contributions) {
    $if(light_object != kInvalidId) {
      const Float2 w = light_contribution_weights(*ctx.scene, light_object);
      diff = ev.diffuse * w.x;
      glos = ev.glossy * w.y;
      sum += ev.diffuse * (w.x - 1.0f);
    };
  }
  $if(is_finite3(sum) & !isnan(ev.pdf) & !isinf(ev.pdf)) {
    out.f_cos = max(sum, make_float3(0.0f));
    out.diffuse_f_cos = max(diff, make_float3(0.0f));
    out.glossy_f_cos = max(glos, make_float3(0.0f));
    out.pdf_w = max(ev.pdf, 0.0f);
  };
  return out;
}

Var<BidirBsdfEval> bidir_eval_subsurface_exit(
    const BidirSurfaceContext &ctx,
    const Var<BidirVertexGpu> &exit_v,
    const Float3 &wo,
    BsdfTransport transport,
    UInt light_shader_flags,
    UInt light_object) noexcept {
  const Float3 exit_ns = select(
      exit_v.ns, exit_v.emission,
      has_flag(exit_v, kFlagSubsurfaceExit) & !has_flag(exit_v, kFlagEmissive) &
          any(exit_v.emission != make_float3(0.0f)));
  return bidir_eval_subsurface_exit(
      ctx, exit_v.p, exit_v.ng, exit_ns, exit_v.ns,
      has_flag(exit_v, kFlagBumpMapCorrection),
      exit_v.diffusion_table, exit_v.wo, wo, transport, light_shader_flags, light_object);
}

Var<BidirBsdfSample> bidir_sample_subsurface_exit(
    const BidirSurfaceContext &ctx,
    const BidirSubsurfaceExit &exit,
    const Float2 &u2,
    BsdfTransport transport) noexcept {
  Var<BidirBsdfSample> out{};
  out.valid = false;
  out.eta = 1.0f;
  shaders::ClosurePool exit_pool{2u, ctx.pool_opts};
  shaders::ShaderData sd = make_exit_shader_data(
      exit.p, exit.ng, exit.ns, exit.bump_map_correction, exit.walk_dir, exit_pool);
  setup_exit_shader_data(ctx, sd, exit_pool, exit.normal, exit.diffusion_table);
  const auto s = shaders::bsdf::sample_selected_closure(
      ctx.kg, sd, {.index = 0u, .random = make_float3(u2.x, u2.y, 0.5f)},
      exit_closure_mask(ctx.scene.get()), transport);
  const auto &ev = s.evaluation;
  $if(ev.pdf > 0.0f) {
    const Float3 w = ev.sum / ev.pdf;
    $if(is_finite3(w) & !is_black(w)) {
      out.wo = safe_normalize(s.wo);
      out.weight = max(w, make_float3(0.0f));
      out.pdf_w = ev.pdf;
      out.eta = select(1.0f, s.eta, abs(s.eta) > 1.0e-6f);
      out.roughness_sq = 1.0f;
      out.label = s.label;
      out.is_delta = false;
      out.is_transmit = false;
      out.valid = true;
    };
  };
  return out;
}

} // namespace psycles::render::detail::bidir
