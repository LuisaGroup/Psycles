#include "phasetree_intersection.h"

#include <psycles/core/device/recording.h>
#include <psycles/scene/phasetree.h>

#include <luisa/dsl/sugar.h>

namespace psycles::render::detail {
namespace {

using namespace luisa::compute;
using luisa::compute::max;
using luisa::compute::min;

constexpr float kPtInf = 1.0e4f;
constexpr std::uint32_t kPtMaxPhases = scene::phasetree_max_phases;
constexpr std::uint32_t kPtEmptyPhase = scene::phasetree_empty_phase;

struct Phase8 {
    Float4 lo;
    Float4 hi;
};

[[nodiscard]] Phase8 pt8_inf() noexcept {
    return {.lo = make_float4(kPtInf), .hi = make_float4(kPtInf)};
}

[[nodiscard]] Float pt_op_su(Expr<float> a, Expr<float> b, Expr<float> r) noexcept {
    const Float kk = max(r, 1.0e-4f);
    const Float h = max(kk - abs(a - b), 0.0f) / kk;
    const Float su = min(a, b) - h * h * h * kk * (1.0f / 6.0f);
    return select(min(a, b), su, r > 1.0e-5f);
}

[[nodiscard]] Float pt_op_sd(Expr<float> a, Expr<float> b, Expr<float> r) noexcept {
    const Float kk = max(r, 1.0e-4f);
    const Float h = max(kk - abs(a + b), 0.0f) / kk;
    const Float sd = max(a, -b) + h * h * h * kk * (1.0f / 6.0f);
    return select(max(a, -b), sd, r > 1.0e-5f);
}

[[nodiscard]] Float pt4_get(Expr<luisa::float4> v, Expr<luisa::uint> i) noexcept {
    Float r = v.x;
    r = select(r, v.y, i == 1u);
    r = select(r, v.z, i == 2u);
    r = select(r, v.w, i == 3u);
    return r;
}

[[nodiscard]] Float4 pt4_set(Expr<luisa::float4> v, Expr<luisa::uint> i, Expr<float> val) noexcept {
    return make_float4(
        select(v.x, val, i == 0u),
        select(v.y, val, i == 1u),
        select(v.z, val, i == 2u),
        select(v.w, val, i == 3u));
}

[[nodiscard]] Float pt4_min(Expr<luisa::float4> v) noexcept {
    return min(min(v.x, v.y), min(v.z, v.w));
}

[[nodiscard]] UInt pt4_min_index(Expr<luisa::float4> v) noexcept {
    const UInt i01 = select(0u, 1u, v.y < v.x);
    const Float v01 = min(v.x, v.y);
    const UInt i23 = select(2u, 3u, v.w < v.z);
    const Float v23 = min(v.z, v.w);
    return select(i01, i23, v23 < v01);
}

[[nodiscard]] Float pt8_get(const Phase8 &v, Expr<luisa::uint> i) noexcept {
    return select(pt4_get(v.hi, i - 4u), pt4_get(v.lo, i), i < 4u);
}

[[nodiscard]] Phase8 pt8_set(const Phase8 &v, Expr<luisa::uint> i, Expr<float> val) noexcept {
    return {.lo = select(v.lo, pt4_set(v.lo, i, val), i < 4u),
            .hi = select(v.hi, pt4_set(v.hi, i - 4u, val), i >= 4u)};
}

[[nodiscard]] Phase8 pt8_single(Expr<float> d, Expr<luisa::uint> m) noexcept {
    return pt8_set(pt8_inf(), m, d);
}

[[nodiscard]] Float pt8_min_phase(const Phase8 &v) noexcept {
    return min(pt4_min(v.lo), pt4_min(v.hi));
}

[[nodiscard]] UInt pt8_min_index(const Phase8 &v) noexcept {
    const Float ml = pt4_min(v.lo);
    const Float mh = pt4_min(v.hi);
    return select(pt4_min_index(v.lo), pt4_min_index(v.hi) + 4u, mh < ml);
}

[[nodiscard]] UInt pt8_active_phase(const Phase8 &v) noexcept {
    const Float m = pt8_min_phase(v);
    return select(UInt{kPtEmptyPhase}, pt8_min_index(v), m < 0.0f);
}

struct Top2Phases {
    Float d0;
    Float d1;
    UInt m0;
    UInt m1;
};

[[nodiscard]] Top2Phases pt8_top2(const Phase8 &v) noexcept {
    Float d0 = kPtInf;
    Float d1 = kPtInf;
    UInt m0 = 0u;
    UInt m1 = 1u;
    const auto fold = [&](Expr<float> val, std::uint32_t idx) noexcept {
        const Bool lt0 = val < d0;
        const Bool lt1 = (!lt0) & (val < d1);
        d1 = select(select(d1, val, lt1), d0, lt0);
        m1 = select(select(m1, UInt{idx}, lt1), m0, lt0);
        d0 = select(d0, val, lt0);
        m0 = select(m0, UInt{idx}, lt0);
    };
    fold(v.lo.x, 0u);
    fold(v.lo.y, 1u);
    fold(v.lo.z, 2u);
    fold(v.lo.w, 3u);
    fold(v.hi.x, 4u);
    fold(v.hi.y, 5u);
    fold(v.hi.z, 6u);
    fold(v.hi.w, 7u);
    return {.d0 = d0, .d1 = d1, .m0 = m0, .m1 = m1};
}

[[nodiscard]] Phase8 pt8_under(const Phase8 &a, const Phase8 &b) noexcept {
    const Float4 al = a.lo;
    const Float4 ah = a.hi;
    const Float a01 = min(al.x, al.y);
    const Float a23 = min(al.z, al.w);
    const Float a45 = min(ah.x, ah.y);
    const Float a67 = min(ah.z, ah.w);
    const Float alo = min(a01, a23);
    const Float ahi = min(a45, a67);
    const Float4 o_lo = make_float4(
        min(min(al.y, a23), ahi),
        min(min(al.x, a23), ahi),
        min(min(a01, al.w), ahi),
        min(min(a01, al.z), ahi));
    const Float4 o_hi = make_float4(
        min(min(ah.y, a67), alo),
        min(min(ah.x, a67), alo),
        min(min(a45, ah.w), alo),
        min(min(a45, ah.z), alo));
    return {.lo = luisa::compute::max(luisa::compute::min(al, b.lo), -o_lo),
            .hi = luisa::compute::max(luisa::compute::min(ah, b.hi), -o_hi)};
}

[[nodiscard]] Phase8 pt8_over(const Phase8 &a, const Phase8 &b) noexcept {
    return pt8_under(b, a);
}

[[nodiscard]] Phase8 pt8_under_single(const Phase8 &a, Expr<float> b, Expr<luisa::uint> m) noexcept {
    return pt8_under(a, pt8_single(b, m));
}

[[nodiscard]] Phase8 pt8_over_single(const Phase8 &a, Expr<float> b, Expr<luisa::uint> m) noexcept {
    return pt8_under(pt8_single(b, m), a);
}

[[nodiscard]] Phase8 pt8_thin_shell(
    Expr<float> f, Expr<float> t, Expr<luisa::uint> m_shell, Expr<luisa::uint> m_inner) noexcept {
    Phase8 v = pt8_set(pt8_inf(), m_shell, abs(f) - t);
    $if((m_inner < kPtMaxPhases) & (m_inner != m_shell)) {
        v = pt8_set(v, m_inner, f + t);
    };
    return v;
}

[[nodiscard]] Phase8 pt8_phase_smooth_over(
    const Phase8 &a, Expr<float> f, Expr<luisa::uint> k, Expr<float> r) noexcept {
    const Float fk = pt_op_su(pt8_get(a, k), f, r);
    const Phase8 res{.lo = max(a.lo, make_float4(-fk)),
                     .hi = max(a.hi, make_float4(-fk))};
    return pt8_set(res, k, fk);
}

[[nodiscard]] Phase8 pt8_contact_smooth_into(
    const Phase8 &a, Expr<float> b, Expr<luisa::uint> mb,
    Expr<float> blend_r, Expr<float> c) noexcept {
    const Float d_a = pt8_min_phase(a);
    const Float s = d_a * c - b * (1.0f - c);
    const Float u = pt_op_su(d_a, b, blend_r);
    const Float delta_u = min(u - min(d_a, b), 0.0f);
    const Float new_phase_d = max(u, -s);
    const Phase8 res{.lo = max(a.lo + delta_u, make_float4(s)),
                     .hi = max(a.hi + delta_u, make_float4(s))};
    return pt8_set(res, mb, min(pt8_get(a, mb), new_phase_d));
}

[[nodiscard]] Phase8 pt8_layered(const Phase8 &a, Expr<float> t, Expr<luisa::uint> m_new) noexcept {
    const Float phi0 = -pt8_min_phase(a);
    const Float layer = max(-phi0 - t, phi0);
    return pt8_under_single(a, layer, m_new);
}

[[nodiscard]] Phase8 pt8_smooth_layered(
    const Phase8 &a, Expr<float> t, Expr<float> r, Expr<luisa::uint> m_new) noexcept {
    const Float ul = pt_op_su(pt_op_su(a.lo.x, a.lo.y, r), pt_op_su(a.lo.z, a.lo.w, r), r);
    const Float uh = pt_op_su(pt_op_su(a.hi.x, a.hi.y, r), pt_op_su(a.hi.z, a.hi.w, r), r);
    const Float u = pt_op_su(ul, uh, r);
    const Float phi0 = -pt8_min_phase(a);
    const Float layer = max(u - t, phi0);
    return pt8_under_single(a, layer, m_new);
}

[[nodiscard]] Phase8 pt8_difference(const Phase8 &a, Expr<float> b) noexcept {
    return {.lo = max(a.lo, make_float4(-b)), .hi = max(a.hi, make_float4(-b))};
}

[[nodiscard]] Phase8 pt8_intersect(const Phase8 &a, Expr<float> b) noexcept {
    return {.lo = max(a.lo, make_float4(b)), .hi = max(a.hi, make_float4(b))};
}

[[nodiscard]] Phase8 pt8_phase_difference(
    const Phase8 &a, Expr<float> b, Expr<luisa::uint> k) noexcept {
    return pt8_set(a, k, max(pt8_get(a, k), -b));
}

[[nodiscard]] Phase8 pt8_phase_intersect(
    const Phase8 &a, Expr<float> b, Expr<luisa::uint> k) noexcept {
    return pt8_set(a, k, max(pt8_get(a, k), b));
}

[[nodiscard]] Phase8 pt8_change(
    const Phase8 &a, Expr<float> b, Expr<luisa::uint> ma, Expr<luisa::uint> mb) noexcept {
    const Float ama = pt8_get(a, ma);
    const Float amb = pt8_get(a, mb);
    const Phase8 c = pt8_set(a, ma, max(ama, -b));
    return pt8_set(c, mb, min(amb, max(ama, b)));
}

[[nodiscard]] Phase8 pt8_shrink(const Phase8 &a, Expr<float> r) noexcept {
    return {.lo = a.lo + r, .hi = a.hi + r};
}

[[nodiscard]] Phase8 pt8_remove(const Phase8 &a, Expr<luisa::uint> m) noexcept {
    return pt8_set(a, m, kPtInf);
}

[[nodiscard]] Phase8 pt8_interface_pair(
    const Phase8 &a, Expr<luisa::uint> i, Expr<luisa::uint> j, Expr<float> eps) noexcept {
    const Float f = max(pt8_get(a, i) - eps, pt8_get(a, j) - eps);
    Phase8 res = pt8_set(pt8_inf(), i, max(f, pt8_get(a, i)));
    return pt8_set(res, j, max(f, pt8_get(a, j)));
}

[[nodiscard]] Float pt_sd_capsule(
    Expr<luisa::float3> p, Expr<luisa::float3> a, Expr<luisa::float3> b, Expr<float> r) noexcept {
    const Float3 pa = p - a;
    const Float3 ba = b - a;
    const Float h = clamp(dot(pa, ba) / max(dot(ba, ba), 1.0e-6f), 0.0f, 1.0f);
    return length(pa - ba * h) - r;
}

[[nodiscard]] Float pt_sd_cylinder(
    Expr<luisa::float3> p, Expr<luisa::float3> a, Expr<luisa::float3> b,
    Expr<float> r, Expr<float> round_r) noexcept {
    const Float3 ba = b - a;
    const Float3 pa = p - a;
    const Float baba = max(dot(ba, ba), 1.0e-6f);
    const Float paba = dot(pa, ba);
    const Float x = length(pa * baba - ba * paba) - r * baba;
    const Float y = abs(paba - baba * 0.5f) - baba * 0.5f;
    const Float x2 = x * x;
    const Float y2 = y * y * baba;
    const Float d = select(
        select(0.0f, x2, x > 0.0f) + select(0.0f, y2, y > 0.0f),
        -min(x2, y2),
        max(x, y) < 0.0f);
    const Float sgn = select(select(0.0f, 1.0f, d > 0.0f), -1.0f, d < 0.0f);
    return (sgn * sqrt(abs(d)) / baba) - round_r;
}

[[nodiscard]] Float pt_sd_capped_cone(
    Expr<luisa::float3> p, Expr<float> h, Expr<float> r1, Expr<float> r2) noexcept {
    const Float2 q = make_float2(length(p.xz()), p.y);
    const Float2 k1 = make_float2(r2, h);
    const Float2 k2 = make_float2(r2 - r1, 2.0f * h);
    const Float ca_x = q.x - min(q.x, select(r2, r1, q.y < 0.0f));
    const Float ca_y = abs(q.y) - h;
    const Float2 ca = make_float2(ca_x, ca_y);
    const Float2 cb = q - k1 + k2 * clamp(dot(k1 - q, k2) / max(dot(k2, k2), 1.0e-6f), 0.0f, 1.0f);
    const Float s = select(1.0f, -1.0f, (cb.x < 0.0f) & (ca.y < 0.0f));
    return s * sqrt(min(dot(ca, ca), dot(cb, cb)));
}

[[nodiscard]] Float pt_sd_spline_ribbon(
    Expr<luisa::float3> q, Expr<luisa::float3> pA, Expr<luisa::float3> pB,
    Expr<luisa::float3> pC, Expr<float> w0, Expr<float> t0,
    Expr<float> w1, Expr<float> t1, Expr<float> twist_rad) noexcept {
    Float best_d = 1.0e5f;
    Float3 prev_pt = pA;
    $for(seg, 4u) {
        const Float t_next = cast<float>(seg + 1u) * 0.25f;
        const Float om = 1.0f - t_next;
        const Float3 next_pt = (om * om) * pA + (2.0f * om * t_next) * pB + (t_next * t_next) * pC;
        const Float seg_mid = (cast<float>(seg) + 0.5f) * 0.25f;
        const Float3 seg_v = next_pt - prev_pt;
        const Float seg_len = max(length(seg_v), 1.0e-4f);
        const Float3 fwd = seg_v / seg_len;
        const Float3 up_ref = select(
            make_float3(1.0f, 0.0f, 0.0f), make_float3(0.0f, 1.0f, 0.0f), abs(fwd.y) < 0.92f);
        const Float3 right0 = normalize(cross(up_ref, fwd));
        const Float3 up0 = cross(fwd, right0);
        const Float ang = twist_rad * seg_mid;
        const Float ca = cos(ang);
        const Float sa = sin(ang);
        const Float3 right = right0 * ca + up0 * sa;
        const Float3 normal = -right0 * sa + up0 * ca;
        const Float3 rel = q - (prev_pt + next_pt) * 0.5f;
        const Float lx = dot(rel, right);
        const Float ly = dot(rel, normal);
        const Float lz = dot(rel, fwd);
        const Float half_w = max(lerp(w0, w1, seg_mid), 0.004f);
        const Float half_t = max(lerp(t0, t1, seg_mid), 0.002f);
        const Float half_l = seg_len * 0.52f;
        const Float r_bevel = min(half_t, half_w) * 0.85f;
        const Float3 box_e = make_float3(
            max(half_w - r_bevel, 0.001f), max(half_t - r_bevel, 0.0005f), half_l);
        const Float3 bv = abs(make_float3(lx, ly, lz)) - box_e;
        const Float d_seg =
            length(max(bv, make_float3(0.0f))) + min(max(bv.x, max(bv.y, bv.z)), 0.0f) - r_bevel;
        best_d = pt_op_su(best_d, d_seg, min(half_t, 0.015f));
        prev_pt = next_pt;
    };
    return best_d;
}

[[nodiscard]] Float pt_sd_arch_vault(
    Expr<luisa::float3> p, Expr<float> span_w, Expr<float> wall_h,
    Expr<float> depth, Expr<float> arch_r, Expr<float> round_r) noexcept {
    const Float3 outer_b =
        abs(p - make_float3(0.0f, wall_h * 0.5f, 0.0f)) - make_float3(span_w, wall_h * 0.5f, depth);
    const Float d_outer = length(max(outer_b, make_float3(0.0f))) +
                          min(max(outer_b.x, max(outer_b.y, outer_b.z)), 0.0f) - round_r;
    const Float arch_cy = max(wall_h - arch_r * 1.25f, arch_r * 0.45f);
    const Float d_rect = max(abs(p.x) - arch_r, p.y - arch_cy);
    const Float d_cyl = length(make_float2(p.x, p.y - arch_cy)) - arch_r;
    const Float d_tunnel = max(min(d_rect, d_cyl), abs(p.z) - (depth + 0.08f));
    return max(d_outer, -d_tunnel);
}

[[nodiscard]] Float pt_sd_hollow_bell(
    Expr<luisa::float3> p, Expr<float> h, Expr<float> r_bot, Expr<float> r_top,
    Expr<float> wall_t, Expr<float> round_r, Expr<float> flare_pow,
    Expr<float> pleat_amp, Expr<float> pleat_freq, Expr<float> ellip_z,
    Expr<float> hem_wave) noexcept {
    const Float hh = max(h, 0.01f);
    const Float fp = max(flare_pow, 0.25f);
    const Float ez = max(ellip_z, 0.35f);
    const Float2 pxz = make_float2(p.x, p.z / ez);
    const Float r_cur = length(pxz);
    const Float ang = atan2(pxz.y, pxz.x);
    const Float y_bot = -hh + hem_wave * sin(ang * 2.0f - 0.6f);
    const Float u = clamp((p.y - y_bot) / max(hh - y_bot, 0.02f), 0.0f, 1.0f);
    const Float t_bell = pow(1.0f - u, fp);
    const Float pleat = pleat_amp * t_bell * sin(ang * max(pleat_freq, 1.0f) + 0.45f);
    const Float target_r = lerp(r_top, r_bot, t_bell) + pleat;
    const Float dr_dy = abs(r_bot - r_top) * fp / max(2.0f * hh, 0.02f);
    const Float lip = 1.0f / sqrt(1.0f + dr_dy * dr_dy + abs(pleat_amp) * max(pleat_freq, 1.0f) * 0.65f);
    const Float d_rad = (r_cur - target_r) * lip * min(ez, 1.0f);
    const Float d_y = max(y_bot - p.y, p.y - hh);
    const Float d_solid = min(max(d_rad, d_y), 0.0f) + length(max(make_float2(d_rad, d_y), make_float2(0.0f)));
    const Float d_side = max(d_rad, -(d_rad + wall_t));
    const Float d_shell = min(max(d_side, d_y), 0.0f) + length(max(make_float2(d_side, d_y), make_float2(0.0f)));
    const Float d_top = max(d_rad, abs(p.y - (hh - wall_t * 0.55f)) - wall_t * 0.55f);
    const Float d_hollow = min(d_shell, d_top);
    return select(d_solid, d_hollow, wall_t > 0.001f) - round_r;
}

[[nodiscard]] Float3 pt_hash33(Expr<luisa::float3> p) noexcept {
    Float3 q = fract(p * make_float3(0.1031f, 0.1030f, 0.0973f));
    q += dot(q, q.yxz() + 33.33f);
    return fract((q.xxy() + q.yxx()) * q.zyx());
}

[[nodiscard]] Float pt_hash31(Expr<luisa::float3> p) noexcept {
    Float3 q = fract(p * 0.1031f);
    q += dot(q, q.zyx() + 31.32f);
    return fract((q.x + q.y) * q.z);
}

[[nodiscard]] Float pt_noise3(Expr<luisa::float3> p) noexcept {
    const Float3 i = floor(p);
    const Float3 f = fract(p);
    const Float3 u = f * f * (3.0f - 2.0f * f);
    const Float n000 = pt_hash31(i + make_float3(0.0f, 0.0f, 0.0f));
    const Float n100 = pt_hash31(i + make_float3(1.0f, 0.0f, 0.0f));
    const Float n010 = pt_hash31(i + make_float3(0.0f, 1.0f, 0.0f));
    const Float n110 = pt_hash31(i + make_float3(1.0f, 1.0f, 0.0f));
    const Float n001 = pt_hash31(i + make_float3(0.0f, 0.0f, 1.0f));
    const Float n101 = pt_hash31(i + make_float3(1.0f, 0.0f, 1.0f));
    const Float n011 = pt_hash31(i + make_float3(0.0f, 1.0f, 1.0f));
    const Float n111 = pt_hash31(i + make_float3(1.0f, 1.0f, 1.0f));
    const Float nx00 = lerp(n000, n100, u.x);
    const Float nx10 = lerp(n010, n110, u.x);
    const Float nx01 = lerp(n001, n101, u.x);
    const Float nx11 = lerp(n011, n111, u.x);
    return lerp(lerp(nx00, nx10, u.y), lerp(nx01, nx11, u.y), u.z);
}

[[nodiscard]] Float pt_fbm2(Expr<luisa::float3> p) noexcept {
    return pt_noise3(p) * 0.65f +
           pt_noise3(p * 2.09f + make_float3(11.3f, 5.7f, 8.9f)) * 0.35f;
}

[[nodiscard]] Float pt_fbm3(Expr<luisa::float3> p) noexcept {
    return pt_noise3(p) * 0.54f +
           pt_noise3(p * 2.11f + make_float3(11.3f, 5.7f, 8.9f)) * 0.30f +
           pt_noise3(p * 4.33f + make_float3(23.1f, 14.9f, 3.7f)) * 0.16f;
}

[[nodiscard]] Float3 pt_voronoi3_edge(Expr<luisa::float3> x) noexcept {
    const Float3 n = floor(x);
    const Float3 f = fract(x);
    Float md1 = 8.0f;
    Float md2 = 8.0f;
    Float cid = 0.0f;
    $for(k, -1, 2) {
        $for(j, -1, 2) {
            $for(i, -1, 2) {
                const Float3 g = make_float3(cast<float>(i), cast<float>(j), cast<float>(k));
                const Float3 o = pt_hash33(n + g) * 0.80f + 0.10f;
                const Float3 r = g + o - f;
                const Float d = dot(r, r);
                $if(d < md1) {
                    md2 = md1;
                    md1 = d;
                    cid = o.x;
                }
                $elif(d < md2) {
                    md2 = d;
                };
            };
        };
    };
    const Float f1 = sqrt(max(md1, 1.0e-6f));
    const Float f2 = sqrt(max(md2, 1.0e-6f));
    return make_float3(f1, f2 - f1, cid);
}

[[nodiscard]] Float3 pt_rot_inv_euler(Expr<luisa::float3> v, Expr<luisa::float3> e) noexcept {
    const Float cz = cos(-e.z);
    const Float sz = sin(-e.z);
    const Float3 r1 = make_float3(v.x * cz - v.y * sz, v.x * sz + v.y * cz, v.z);
    const Float cy = cos(-e.y);
    const Float sy = sin(-e.y);
    const Float3 r2 = make_float3(r1.x * cy + r1.z * sy, r1.y, -r1.x * sy + r1.z * cy);
    const Float cx = cos(-e.x);
    const Float sx = sin(-e.x);
    return make_float3(r2.x, r2.y * cx - r2.z * sx, r2.y * sx + r2.z * cx);
}

[[nodiscard]] Float pt_wrap_angle(Expr<float> d) noexcept {
    constexpr float kPi = 3.14159265359f;
    constexpr float kTwoPi = 6.28318530718f;
    return d - kTwoPi * floor((d + kPi) * (1.0f / kTwoPi));
}

[[nodiscard]] Float pt_brim_kernel(Expr<float> x) noexcept {
    const Float ax = min(abs(x), 1.0f);
    const Float s = 1.0f - ax * ax;
    return s * s * s;
}

[[nodiscard]] Float pt_smoothstep_deriv(Expr<float> e0, Expr<float> e1, Expr<float> x) noexcept {
    const Float span = max(e1 - e0, 1.0e-6f);
    const Float t = (x - e0) / span;
    const Bool inside = (t > 0.0f) & (t < 1.0f);
    return select(0.0f, (6.0f * t * (1.0f - t)) / span, inside);
}

[[nodiscard]] Float2 pt_brim_disp(
    Expr<float> theta, Expr<luisa::float4> p0,
    Expr<luisa::float4> p1, Expr<luisa::float4> p2) noexcept {
    const Float r0 = p0.x;
    const Float theta0 = p0.z;
    const Float arc_r = max(p0.w, 1.0e-4f);
    const Float sign_s = select(1.0f, p2.y, abs(p2.y) > 0.5f);
    const Float s = sign_s * r0 * pt_wrap_angle(theta - theta0);
    const Float u = s / arc_r;
    const Float ku = pt_brim_kernel(u);
    const Float kl = pt_brim_kernel((u - p1.z) / max(p1.w, 1.0e-4f));
    return make_float2(p1.x * ku + p1.y * kl, p2.x * ku);
}

[[nodiscard]] Float3 pt_brim_inverse(
    Expr<luisa::float3> p_d, Expr<luisa::float4> p0,
    Expr<luisa::float4> p1, Expr<luisa::float4> p2) noexcept {
    const Float r0 = p0.x;
    const Float r_in = p0.y;
    const Float rd = length(p_d.xz());
    Float3 p_s = p_d;
    $if(rd > 1.0e-6f) {
        const Float theta = atan2(p_d.x, p_d.z);
        const Float2 disp = pt_brim_disp(theta, p0, p1, p2);
        const Float dy = disp.x;
        const Float dr = disp.y;
        $if((abs(dy) > 1.0e-9f) | (abs(dr) > 1.0e-9f)) {
            Float rs = rd;
            $if(abs(dr) > 1.0e-9f) {
                rs = rd - smoothstep(r_in, r0, rd) * dr;
                $for(it, 5u) {
                    static_cast<void>(it);
                    const Float f = rs + smoothstep(r_in, r0, rs) * dr - rd;
                    const Float fp = 1.0f + pt_smoothstep_deriv(r_in, r0, rs) * dr;
                    rs -= f / max(fp, 0.1f);
                };
            };
            const Float m = smoothstep(r_in, r0, rs);
            const Float r_scale = rs / rd;
            p_s = make_float3(p_d.x * r_scale, p_d.y - m * dy, p_d.z * r_scale);
        };
    };
    return p_s;
}

[[nodiscard]] Float eval_primitive(
    Expr<luisa::uint> code, Expr<luisa::float3> q,
    Expr<luisa::float4> p0, Expr<luisa::float4> p1, Expr<luisa::float4> p2,
    Expr<luisa::uint> aux) noexcept {
    const auto prim_fn = core::device::record_once([]() noexcept {
        Callable fn{[](UInt code, Float3 q, Float4 p0, Float4 p1, Float4 p2, UInt aux) noexcept -> Float {
            using Op = scene::PhaseTreeOpCode;
            Float pd = 1.0e5f;
            $if(code == static_cast<std::uint32_t>(Op::sphere)) {
                pd = length(q - p0.xyz()) - p0.w;
            }
            $elif(code == static_cast<std::uint32_t>(Op::ellipsoid)) {
                const Float3 rad = max(p1.xyz(), make_float3(0.004f));
                const Float3 ep = q - p0.xyz();
                const Float k0 = length(ep / rad);
                const Float k1 = length(ep / (rad * rad));
                pd = select(-min(rad.x, min(rad.y, rad.z)),
                            k0 * (k0 - 1.0f) / max(k1, 1.0e-5f),
                            k0 > 1.0e-5f);
            }
            $elif(code == static_cast<std::uint32_t>(Op::capsule)) {
                pd = pt_sd_capsule(q, p0.xyz(), p1.xyz(), p0.w);
            }
            $elif(code == static_cast<std::uint32_t>(Op::rounded_cone)) {
                pd = pt_sd_capped_cone(q - p0.xyz(), p0.w, p1.x, p1.y) - p1.w;
            }
            $elif(code == static_cast<std::uint32_t>(Op::rounded_box)) {
                const Float3 bv = abs(q - p0.xyz()) - p1.xyz();
                pd = length(max(bv, make_float3(0.0f))) + min(max(bv.x, max(bv.y, bv.z)), 0.0f) - p1.w;
            }
            $elif(code == static_cast<std::uint32_t>(Op::torus)) {
                const Float3 tp = q - p0.xyz();
                const Float2 tq = make_float2(length(tp.xz()) - p0.w, tp.y);
                pd = length(tq) - p1.x;
            }
            $elif(code == static_cast<std::uint32_t>(Op::hex_prism)) {
                const Float3 hp = abs(q - p0.xyz());
                const Float2 k_hex = make_float2(-0.8660254f, 0.5f);
                Float2 pxz = make_float2(hp.x, hp.z);
                pxz -= 2.0f * min(dot(k_hex, pxz), 0.0f) * k_hex;
                const Float h_r = p0.w;
                const Float2 d2 = make_float2(
                    length(pxz - make_float2(clamp(pxz.x, -0.57735027f * h_r, 0.57735027f * h_r), h_r)) *
                        select(1.0f, -1.0f, pxz.y < h_r),
                    hp.y - p1.x);
                pd = min(max(d2.x, d2.y), 0.0f) + length(max(d2, make_float2(0.0f))) - p1.w;
            }
            $elif(code == static_cast<std::uint32_t>(Op::gear_wheel)) {
                const Float3 gp = q - p0.xyz();
                const Float pitch_r = p0.w;
                const Float half_th = max(p1.x, 0.01f);
                const Float tooth_d = p1.y;
                const Float bore_r = p1.z;
                const Float n_teeth = max(p1.w, 4.0f);
                const Float bevel = max(p2.w, 0.004f);
                const Float rad = length(gp.xz());
                const Float ang = atan2(gp.z, gp.x);
                const Float sector = 6.2831853f / n_teeth;
                const Float local_a =
                    abs(fmod(ang + 6.2831853f + sector * 0.5f, sector) - sector * 0.5f) / (sector * 0.5f);
                const Float trap_w = clamp((0.56f - local_a) * 5.2f, 0.0f, 1.0f);
                const Float cos_w = clamp(cos(ang * n_teeth) * 2.2f, -1.0f, 1.0f) * 0.5f + 0.5f;
                const Bool use_trap = (aux & (1u << 16u)) != 0u;
                const Float outer_r = pitch_r + select(cos_w, trap_w, use_trap) * tooth_d;
                const Float d_rad = max((rad - outer_r) * select(0.72f, 0.62f, use_trap), bore_r - rad);
                const Float d_ax = abs(gp.y) - half_th;
                const Float2 gw = make_float2(d_rad, d_ax);
                pd = min(max(gw.x, gw.y), 0.0f) + length(max(gw, make_float2(0.0f))) - bevel;
            }
            $elif(code == static_cast<std::uint32_t>(Op::spline_tube)) {
                const Float3 pA = p0.xyz();
                const Float3 pB = p1.xyz();
                const Float3 pC = p2.xyz();
                const Float r0 = p0.w;
                const Float r1 = select(r0, p1.w, p1.w > 1.0e-4f);
                Float3 prev_pt = pA;
                Float best_t = 1.0e5f;
                $for(seg, 4u) {
                    const Float t1 = cast<float>(seg + 1u) * 0.25f;
                    const Float omt = 1.0f - t1;
                    const Float3 next_pt = (omt * omt) * pA + (2.0f * omt * t1) * pB + (t1 * t1) * pC;
                    const Float r_seg = lerp(r0, r1, (cast<float>(seg) + 0.5f) * 0.25f);
                    best_t = min(best_t, pt_sd_capsule(q, prev_pt, next_pt, max(r_seg, 0.004f)));
                    prev_pt = next_pt;
                };
                pd = best_t;
            }
            $elif(code == static_cast<std::uint32_t>(Op::spline_ribbon)) {
                const Float w0 = max(p0.w, 0.006f);
                const Float t0 = max(p1.w, 0.003f);
                const UInt w1_q = (aux >> 16u) & 0xFFu;
                const UInt tw_q = (aux >> 24u) & 0xFFu;
                const Float w1_ratio = select(1.0f, cast<float>(w1_q) * (2.0f / 255.0f), w1_q > 0u);
                const Float twist_rad = select(0.0f, (cast<float>(tw_q) * (1.0f / 255.0f) - 0.5f) * 6.2831853f, tw_q > 0u);
                pd = pt_sd_spline_ribbon(q, p0.xyz(), p1.xyz(), p2.xyz(), w0, t0,
                                         w0 * w1_ratio, t0 * (0.45f + 0.55f * w1_ratio), twist_rad);
            }
            $elif(code == static_cast<std::uint32_t>(Op::arch_vault)) {
                pd = pt_sd_arch_vault(q - p0.xyz(), max(p0.w, 0.05f), max(p1.x, 0.05f),
                                      max(p1.y, 0.05f), max(p1.z, 0.02f), max(p1.w, 0.005f));
            }
            $elif(code == static_cast<std::uint32_t>(Op::cylinder)) {
                pd = pt_sd_cylinder(q, p0.xyz(), p1.xyz(), max(p0.w, 0.004f), max(p1.w, 0.0f));
            }
            $elif(code == static_cast<std::uint32_t>(Op::hollow_bell)) {
                const UInt ez_q = (aux >> 16u) & 0xFFu;
                const UInt hw_q = (aux >> 24u) & 0xFFu;
                const Float ellip_z = select(1.0f, cast<float>(ez_q) * (2.0f / 255.0f), ez_q > 0u);
                const Float hem_wave = cast<float>(hw_q) * 0.001f;
                pd = pt_sd_hollow_bell(q - p0.xyz(), p0.w, p1.x, p1.y, p1.z, p1.w,
                                       select(1.0f, p2.x, p2.x > 0.01f), p2.y,
                                       select(4.0f, p2.z, p2.z > 0.5f), ellip_z, hem_wave);
            }
            $elif(code == static_cast<std::uint32_t>(Op::thumb_indent)) {
                pd = length(q - p0.xyz()) - p0.w;
            };
            return pd;
        }};
        fn.set_name("phasetree_eval_primitive");
        return fn;
    });
    return prim_fn(code, q, p0, p1, p2, aux);
}

[[nodiscard]] Float2 pt_read_poly2d_v6(
    const BufferVar<PhaseTreeOpGpu> &buf,
    Expr<luisa::uint> base_op,
    Expr<luisa::uint> idx) noexcept {
    const UInt op_idx = base_op + (idx / 6u);
    const UInt lane = idx - (idx / 6u) * 6u;
    const Var<PhaseTreeOpGpu> op = buf.read(op_idx);
    const Float4 vec = select(select(op.p0, op.p1, lane >= 2u), op.p2, lane >= 4u);
    return select(vec.xy(), vec.zw(), (lane & 1u) != 0u);
}

[[nodiscard]] Float4 pt_read_poly4d_v3(
    const BufferVar<PhaseTreeOpGpu> &buf,
    Expr<luisa::uint> base_op,
    Expr<luisa::uint> idx) noexcept {
    const UInt op_idx = base_op + (idx / 3u);
    const UInt lane = idx - (idx / 3u) * 3u;
    const Var<PhaseTreeOpGpu> op = buf.read(op_idx);
    return select(select(op.p0, op.p1, lane == 1u), op.p2, lane == 2u);
}

[[nodiscard]] Float pt_sd_poly2d_v6(
    Expr<luisa::float2> q,
    const BufferVar<PhaseTreeOpGpu> &buf,
    Expr<luisa::uint> base_op,
    Expr<luisa::uint> n_verts) noexcept {
    Float d2_min = 1.0e12f;
    Float sgn = 1.0f;
    Float2 v_prev = pt_read_poly2d_v6(buf, base_op, n_verts - 1u);
    $for(i, n_verts) {
        const Float2 v_cur = pt_read_poly2d_v6(buf, base_op, i);
        const Float2 e = v_cur - v_prev;
        const Float2 a = q - v_prev;
        const Float t = clamp(dot(a, e) / max(dot(e, e), 1.0e-12f), 0.0f, 1.0f);
        const Float2 b = a - e * t;
        d2_min = min(d2_min, dot(b, b));
        const Bool c1 = q.y >= v_prev.y;
        const Bool c2 = q.y < v_cur.y;
        const Bool c3 = (e.x * a.y) > (e.y * a.x);
        $if((c1 & c2 & c3) | ((!c1) & (!c2) & (!c3))) {
            sgn = -sgn;
        };
        v_prev = v_cur;
    };
    return sgn * sqrt(d2_min);
}

[[nodiscard]] Float3 pt_sd_poly4d_v3(
    Expr<luisa::float2> q,
    const BufferVar<PhaseTreeOpGpu> &buf,
    Expr<luisa::uint> base_op,
    Expr<luisa::uint> n_verts) noexcept {
    Float d2_min = 1.0e12f;
    Float best_a = 0.0f;
    Float best_b = 0.0f;
    Float sgn = 1.0f;
    Float4 v_prev = pt_read_poly4d_v3(buf, base_op, n_verts - 1u);
    $for(i, n_verts) {
        const Float4 v_cur = pt_read_poly4d_v3(buf, base_op, i);
        const Float2 e = v_cur.xy() - v_prev.xy();
        const Float2 a = q - v_prev.xy();
        const Float t = clamp(dot(a, e) / max(dot(e, e), 1.0e-12f), 0.0f, 1.0f);
        const Float2 b = a - e * t;
        const Float d2 = dot(b, b);
        $if(d2 < d2_min) {
            d2_min = d2;
            best_a = lerp(v_prev.z, v_cur.z, t);
            best_b = lerp(v_prev.w, v_cur.w, t);
        };
        const Bool c1 = q.y >= v_prev.y;
        const Bool c2 = q.y < v_cur.y;
        const Bool c3 = (e.x * a.y) > (e.y * a.x);
        $if((c1 & c2 & c3) | ((!c1) & (!c2) & (!c3))) {
            sgn = -sgn;
        };
        v_prev = v_cur;
    };
    return make_float3(sgn * sqrt(d2_min), best_a, best_b);
}

[[nodiscard]] Float pt_sidewall_profile_sdf(
    Expr<float> d2d,
    Expr<float> depth_y,
    Expr<float> glaze_t,
    Expr<float> a_bot,
    Expr<float> b_knee,
    Expr<float> z_knee,
    Expr<float> chamfer_c) noexcept {
    const Float gt = max(glaze_t, 1.0e-4f);
    const Float y_cl = clamp(depth_y, 0.0f, gt);
    const Float y1 = clamp(z_knee, 0.05f, 0.95f) * gt;
    const Float y_rem = max(gt - y1, 1.0e-5f);
    const Float xw = select(
        b_knee + (a_bot - b_knee) * ((y_cl - y1) / y_rem),
        b_knee * (y_cl / y1),
        y_cl <= y1);
    const Float sgn = select(-1.0f, 1.0f, d2d >= xw);
    const auto seg_d2 = [&](Expr<float> x0, Expr<float> y0, Expr<float> x1, Expr<float> y1_) noexcept -> Float {
        const Float2 e = make_float2(x1 - x0, y1_ - y0);
        const Float2 a = make_float2(d2d - x0, y_cl - y0);
        const Float t = clamp(dot(a, e) / max(dot(e, e), 1.0e-12f), 0.0f, 1.0f);
        const Float2 r = a - e * t;
        return dot(r, r);
    };
    Float d_wall = sgn * sqrt(min(seg_d2(0.0f, 0.0f, b_knee, y1),
                                  seg_d2(b_knee, y1, a_bot, gt)));
    $if(chamfer_c > 1.0e-6f) {
        const Float d_ch = (d2d + depth_y - chamfer_c) * 0.70710678f;
        d_wall = min(d_wall, d_ch);
    };
    return d_wall;
}

// Evaluates `(alpha, d_new)` for Experiment 04 SCULPT_GLAZE_FRACTURE in one shared Callable.
// Returns `Float2(alpha, d_new)` where `alpha == 0` outside W + blend_w (bit-exact Op 9)
// and `alpha == 1` strictly inside W (pure fracture polygon + sidewall profile).
[[nodiscard]] Float2 eval_glaze_fracture_patch(
    Expr<luisa::float3> p_work,
    Expr<float> d_bisque,
    Expr<float> glaze_t,
    const BufferVar<PhaseTreeOpGpu> &op_buf,
    Expr<luisa::uint> hdr_idx) noexcept {
    const auto patch_fn = core::device::record_once([]() noexcept {
        Callable fn{[](Float3 pw, Float d_bis, Float gt,
                       BufferVar<PhaseTreeOpGpu> buf, UInt h_idx) noexcept -> Float2 {
            const Var<PhaseTreeOpGpu> hdr = buf.read(h_idx);
            const Float y_gate = hdr.p1.w;
            Float alpha = 0.0f;
            Float d_new = 1.0e4f;
            $if(pw.y >= y_gate) {
                const Float u = pw.x * hdr.p0.x + pw.z * hdr.p0.y;
                const Float v = pw.x * hdr.p0.z + pw.z * hdr.p0.w;
                $if((u >= hdr.p2.x) & (u <= hdr.p2.y) & (v >= hdr.p2.z) & (v <= hdr.p2.w)) {
                    const UInt meta_v = hdr.meta.z;
                    const UInt meta_ops = hdr.meta.w;
                    const UInt n_win_v = (meta_v >> 4u) & 0xFFu;
                    const UInt n_poly_v = (meta_v >> 12u) & 0xFFu;
                    const UInt n_isl_v = (meta_v >> 20u) & 0xFFu;
                    const UInt n_win_ops = meta_ops & 0xFFu;
                    const UInt n_poly_ops = (meta_ops >> 8u) & 0xFFu;
                    const Float blend_w = max(hdr.p1.x, 1.0e-4f);
                    const Float z_knee = hdr.p1.y;
                    const Float chamfer_c = hdr.p1.z;

                    const UInt win_base = h_idx + 2u;
                    const Float2 q = make_float2(u, v);
                    const Float dw = pt_sd_poly2d_v6(q, buf, win_base, n_win_v);
                    $if(dw < blend_w) {
                        alpha = select(1.0f - smoothstep(0.0f, blend_w, dw), 1.0f, dw <= 0.0f);
                        const Float gt_safe = max(gt, 0.003f);
                        const Float depth_y = gt_safe - d_bis;
                        const UInt poly_base = win_base + n_win_ops;
                        const Float3 mp = pt_sd_poly4d_v3(q, buf, poly_base, n_poly_v);
                        Float d_wall = pt_sidewall_profile_sdf(
                            mp.x, depth_y, gt_safe, mp.y, mp.z, z_knee, chamfer_c);

                        // Optional B3 local conchoidal shoulder micro-spall wedge (exact 1-Lipschitz 3-plane cut)
                        const Var<PhaseTreeOpGpu> scfg = buf.read(h_idx + 1u);
                        $if(scfg.p2.w > 0.5f) {
                            const Float2 sp0 = scfg.p0.xy();
                            const Float2 sp1 = scfg.p0.zw();
                            const Float2 sn = scfg.p1.xy();
                            const Float sdx = scfg.p1.z;
                            const Float szw = scfg.p1.w;
                            const Float sbw = scfg.p2.z;
                            const Float2 sv = sp1 - sp0;
                            const Float slen = max(length(sv), 1.0e-5f);
                            const Float2 sdir = sv / slen;
                            const Float2 rel = q - sp0;
                            const Float s_along = dot(rel, sdir);
                            const Float x_perp = dot(rel, sn);
                            const Float yw = szw * gt_safe;
                            const Float nx_w = yw;
                            const Float ny_w = sdx - sbw;
                            const Float nl_w = max(sqrt(nx_w * nx_w + ny_w * ny_w), 1.0e-6f);
                            const Float d_wp = ((x_perp - sdx) * nx_w + depth_y * ny_w) / nl_w;
                            const Float d_e0 = (-s_along) * 0.85f + (depth_y - yw) * 0.52f;
                            const Float d_e1 = (s_along - slen) * 0.85f + (depth_y - yw) * 0.52f;
                            const Float d_spall = max(d_wp, max(d_e0, d_e1));
                            d_wall = min(d_wall, d_spall);
                        };

                        // Optional A3 bisque-supported residual glaze island (independent 1-Lipschitz union!)
                        $if(n_isl_v >= 3u) {
                            const UInt isl_base = poly_base + n_poly_ops;
                            const Float d_isl_2d = -pt_sd_poly2d_v6(q, buf, isl_base, n_isl_v);
                            const Float d_isl_wall = pt_sidewall_profile_sdf(
                                d_isl_2d, depth_y, gt_safe, scfg.p2.x, scfg.p2.y, z_knee, chamfer_c);
                            d_wall = max(d_wall, d_isl_wall);
                        };
                        d_new = d_wall;
                    };
                };
            };
            return make_float2(alpha, d_new);
        }};
        fn.set_name("phasetree_eval_glaze_fracture");
        return fn;
    });
    return patch_fn(p_work, d_bisque, glaze_t, op_buf, hdr_idx);
}

// Experiment 05 E2: True 3D swept thin-sheet paint repair film with localized overhanging curl flaps.
// Evaluated over the exact underlying substrate distance `d_sub = pt8_min_phase(cur)` so adhered film
// conforms smoothly across glaze/clay fracture steps while curled corners bend past 90 deg with real
// air cavity, visible backface, and zero light leak at the adhered hinge.
[[nodiscard]] Float eval_paint_patch_sdf(
    Expr<luisa::float3> p_work,
    Expr<float> d_sub,
    const BufferVar<PhaseTreeOpGpu> &op_buf,
    Expr<luisa::uint> hdr_idx) noexcept {
    const auto paint_fn = core::device::record_once([]() noexcept {
        Callable fn{[](Float3 pw, Float d_sub_in,
                       BufferVar<PhaseTreeOpGpu> buf, UInt h_idx) noexcept -> Float {
            const Var<PhaseTreeOpGpu> hdr = buf.read(h_idx);
            const Float az0 = hdr.p0.x;
            const Float y0 = hdr.p0.y;
            const Float r_ref = max(hdr.p0.z, 0.05f);
            const Float t_paint = max(hdr.p0.w, 4.0e-4f);

            const Float r_xz = length(pw.xz());
            const Float az = atan2(pw.x, pw.z);
            const Float u = r_ref * pt_wrap_angle(az - az0);
            const Float v = (pw.y - y0) + max(0.155f - r_xz, 0.0f) * smoothstep(0.34f, 0.39f, pw.y);

            const Float du_bb = max(hdr.p2.x - u, u - hdr.p2.y);
            const Float dv_bb = max(hdr.p2.z - v, v - hdr.p2.w);
            const Float d_uv_bb = max(du_bb, dv_bb);
            const Float d_h_bb = max(-d_sub_in - 0.012f, d_sub_in - 0.032f);
            const Float d_bb = max(d_uv_bb, d_h_bb);
            Float out_d = max(d_bb + 0.004f, 0.008f);

            $if((d_bb < 0.026f) & (r_xz > 0.045f)) {
                const UInt meta_w = hdr.meta.w;
                const UInt n_poly_v = (meta_w >> 8u) & 0xFFu;
                const UInt n_flaps = (meta_w >> 16u) & 0x0Fu;
                const UInt poly_base = h_idx + 1u + n_flaps;
                const Float2 q = make_float2(u, v);

                const Float d_poly = pt_sd_poly2d_v6(q, buf, poly_base, n_poly_v);
                // Optional subtle localized debonding blister inside the adhered body
                Float h_blister = 0.0f;
                $if((hdr.p1.z > 1.0e-4f) & (hdr.p1.w > 1.0e-5f)) {
                    const Float rb = length(q - hdr.p1.xy()) / hdr.p1.z;
                    const Float s_b = max(1.0f - rb * rb, 0.0f);
                    h_blister = hdr.p1.w * s_b * s_b;
                };

                // Slight edge taper on adhered brush borders, tucked -0.35 mm into substrate to prevent light leak
                const Float edge_t = t_paint * (0.55f + 0.45f * smoothstep(0.0f, 0.003f, -d_poly));
                const Float h_bot = select(-0.00035f, h_blister, h_blister > 1.0e-5f);
                const Float h_top = edge_t + h_blister;
                const Float d_h = max(h_bot - d_sub_in, d_sub_in - h_top);
                const Float bevel = min(t_paint * 0.22f, 0.00025f);
                const Float2 qb = max(make_float2(d_poly + bevel, d_h + bevel), make_float2(0.0f));
                Float d_adhered = length(qb) + min(max(d_poly + bevel, d_h + bevel), 0.0f) - bevel;

                Float d_flaps_min = kPtInf;
                $for(fi, n_flaps) {
                    const Var<PhaseTreeOpGpu> fl = buf.read(h_idx + 1u + fi);
                    const Float2 h_pt = fl.p0.xy();
                    const Float2 n_out = fl.p0.zw();
                    const Float2 t_dir = make_float2(-n_out.y, n_out.x);
                    const Float l_flap = max(fl.p1.x, 0.002f);
                    const Float s_min = fl.p1.y;
                    const Float s_max = fl.p1.z;
                    const Float theta_max = fl.p1.w;
                    const Float curl_pow = max(fl.p2.x, 1.0f);
                    const Float asym_mode = fl.p2.y;
                    const Float l_var = fl.p2.z;
                    const Float t_flap = max(t_paint * max(fl.p2.w, 0.4f), 3.5e-4f);

                    const Float2 rel = q - h_pt;
                    const Float xi = dot(rel, n_out);
                    const Float s = dot(rel, t_dir);

                    // Trim adhered flat patch cleanly inside the peeling strip (xi > 0, s in [s_min, s_max])
                    const Float d_cut = max(-xi, max(s_min - s, s - s_max));
                    d_adhered = max(d_adhered, -d_cut);

                    const Float d_s = max(s_min - s, s - s_max);
                    $if((d_s < 0.022f) & (xi > -0.020f) & (xi < l_flap + 0.022f)) {
                        const Float u_s = clamp((s - s_min) / max(s_max - s_min, 1.0e-4f), 0.0f, 1.0f);
                        const Float w_asym = u_s * u_s * (3.0f - 2.0f * u_s);
                        const Float w_sym = 16.0f * u_s * u_s * (1.0f - u_s) * (1.0f - u_s);
                        const Float w_s = select(w_sym, w_asym, asym_mode > 0.5f);
                        const Float theta_loc = theta_max * w_s;
                        const Float l_eff = max(
                            l_flap * (1.0f + l_var * (sin(u_s * 3.1415926f) - 0.5f)),
                            0.002f);
                        const Float du = l_eff * (1.0f / 6.0f);
                        const Float h0 = 0.5f * t_flap;
                        const Float2 q2 = make_float2(xi, d_sub_in);

                        // 6-segment inextensible Euler-spiral swept centerline (supports curl > 90 deg!)
                        Float2 prev = make_float2(0.0f, h0);
                        Float min_d2 = 1.0e12f;
                        $for(seg, 6u) {
                            const Float fm = (cast<float>(seg) + 0.5f) * (1.0f / 6.0f);
                            const Float ang = theta_loc * pow(fm, curl_pow);
                            const Float2 nxt = prev + make_float2(cos(ang), sin(ang)) * du;
                            const Float2 e = nxt - prev;
                            const Float2 a = q2 - prev;
                            const Float tt = clamp(dot(a, e) / max(dot(e, e), 1.0e-12f), 0.0f, 1.0f);
                            const Float2 rr = a - e * tt;
                            min_d2 = min(min_d2, dot(rr, rr));
                            prev = nxt;
                        };
                        const Float d_cross = sqrt(min_d2) - h0;
                        const Float2 qf = max(make_float2(d_cross, d_s), make_float2(0.0f));
                        const Float d_flap_3d = (length(qf) + min(max(d_cross, d_s), 0.0f)) * 0.72f;
                        d_flaps_min = min(d_flaps_min, d_flap_3d);
                    };
                };
                out_d = min(d_adhered * 0.85f, d_flaps_min);
            };
            return out_d;
        }};
        fn.set_name("phasetree_eval_paint_patch");
        return fn;
    });
    return paint_fn(p_work, d_sub, op_buf, hdr_idx);
}

struct PhaseTreeEval {
    Phase8 phases;
    Float sculpt_depth;
    Float glaze_thickness;
    UInt glaze_phase;
    UInt groove_first_op;
    UInt groove_op_count;
    UInt groove_total_knots;
};

[[nodiscard]] Float eval_brim_slice_min_phase(
    Expr<luisa::float3> p_query,
    const BufferVar<PhaseTreeOpGpu> &op_buf,
    Expr<luisa::uint> op_offset,
    Expr<luisa::uint> start_i,
    Expr<luisa::uint> end_i,
    Expr<luisa::float4> gp0,
    Expr<luisa::float4> gp1,
    Expr<luisa::float4> gp2) noexcept {
    const auto slice_fn = core::device::record_once([]() noexcept {
        Callable fn{[](Float3 p_q, BufferVar<PhaseTreeOpGpu> buf,
                       UInt off, UInt s_i, UInt e_i,
                       Float4 bp0, Float4 bp1, Float4 bp2) noexcept -> Float {
            using Op = scene::PhaseTreeOpCode;
            using Comb = scene::PhaseTreeCombineOp;

            const Float3 p_w = pt_brim_inverse(p_q, bp0, bp1, bp2);
            Phase8 cur = pt8_inf();
            UInt mirror_mask = 0u;
            Float3 mirror_pivot = make_float3(0.0f);
            Float polar_cnt = 0.0f;
            Float3 polar_center = make_float3(0.0f);
            Float polar_rad_off = 0.0f;
            Float polar_phase = 0.0f;
            Float3 q_xf = p_w;
            Float xf_sc = 1.0f;

            UInt j = s_i;
            $while(j < e_i) {
                const Var<PhaseTreeOpGpu> op = buf.read(off + j);
                const UInt code = op.meta.x;
                $if(code == static_cast<std::uint32_t>(Op::symmetry_mirror)) {
                    mirror_mask = op.meta.w;
                    mirror_pivot = op.p0.xyz();
                }
                $elif(code == static_cast<std::uint32_t>(Op::polar_repeat)) {
                    polar_cnt = op.p1.w;
                    polar_center = op.p0.xyz();
                    polar_rad_off = op.p2.x;
                    polar_phase = op.p2.y;
                }
                $elif(code == static_cast<std::uint32_t>(Op::local_xform)) {
                    $if(op.meta.w != 0u) {
                        const Float3 xs = max(abs(op.p2.xyz()), make_float3(0.05f));
                        q_xf = pt_rot_inv_euler(p_w - op.p0.xyz(), op.p1.xyz()) / xs;
                        xf_sc = min(xs.x, min(xs.y, xs.z));
                    }
                    $else {
                        q_xf = p_w;
                        xf_sc = 1.0f;
                    };
                }
                $elif(code == static_cast<std::uint32_t>(Op::asym_warp)) {
                    const Float seed = op.p0.w;
                    const Float3 amp = op.p1.xyz();
                    const Float freq = max(op.p1.w, 1.0f);
                    const Float w1 = sin(p_w.x * freq + seed) *
                                     cos(p_w.y * (freq * 0.88f) - seed * 0.7f) *
                                     sin(p_w.z * (freq * 1.07f) + seed * 1.3f);
                    const Float w2 = sin((p_w.x + p_w.z) * (freq * 1.65f) + seed) *
                                     cos((p_w.y - p_w.x) * (freq * 1.45f));
                    const Float disp = w1 * amp.x + w2 * amp.y + (sin(p_w.y * freq * 0.7f + seed) * amp.z);
                    cur.lo += disp;
                    cur.hi += disp;
                }
                $elif(code == static_cast<std::uint32_t>(Op::clay_round)) {
                    cur.lo -= op.p0.w;
                    cur.hi -= op.p0.w;
                }
                $elif(code < static_cast<std::uint32_t>(Op::asym_warp)) {
                    Float3 q = q_xf;
                    Float scale_corr = xf_sc;
                    $if(mirror_mask != 0u) {
                        Float3 mp = q - mirror_pivot;
                        $if((mirror_mask & 1u) != 0u) { mp.x = abs(mp.x); };
                        $if((mirror_mask & 2u) != 0u) { mp.y = abs(mp.y); };
                        $if((mirror_mask & 4u) != 0u) { mp.z = abs(mp.z); };
                        q = mp + mirror_pivot;
                    };
                    $if(polar_cnt >= 2.0f) {
                        const Float3 pp = q - polar_center;
                        const Float sector = 6.2831853f / polar_cnt;
                        const Float ang = atan2(pp.z, pp.x) - polar_phase;
                        const Float snapped = floor(ang / sector + 0.5f) * sector + polar_phase;
                        const Float ca = cos(snapped);
                        const Float sa = sin(snapped);
                        q = make_float3(pp.x * ca + pp.z * sa - polar_rad_off,
                                        pp.y,
                                        -pp.x * sa + pp.z * ca);
                        scale_corr *= 0.72f;
                    };
                    const Float pd = eval_primitive(code, q, op.p0, op.p1, op.p2, op.meta.w) * scale_corr;
                    const UInt comb = op.meta.y;
                    const UInt ph = op.meta.w & 7u;
                    const Float k_val = max(op.p2.w, 0.004f);
                    $if((comb == static_cast<std::uint32_t>(Comb::csg_union)) |
                        (comb == static_cast<std::uint32_t>(Comb::pt_over))) {
                        cur = pt8_over_single(cur, pd, ph);
                    }
                    $elif(comb == static_cast<std::uint32_t>(Comb::pt_under)) {
                        cur = pt8_under_single(cur, pd, ph);
                    }
                    $elif((comb == static_cast<std::uint32_t>(Comb::csg_smin)) |
                          (comb == static_cast<std::uint32_t>(Comb::pt_phase_smooth_over))) {
                        cur = pt8_phase_smooth_over(cur, pd, ph, k_val);
                    }
                    $elif(comb == static_cast<std::uint32_t>(Comb::csg_subtract)) {
                        cur = pt8_difference(cur, pd);
                    }
                    $elif(comb == static_cast<std::uint32_t>(Comb::csg_smax)) {
                        cur.lo = make_float4(
                            pt_op_sd(cur.lo.x, pd, k_val),
                            pt_op_sd(cur.lo.y, pd, k_val),
                            pt_op_sd(cur.lo.z, pd, k_val),
                            pt_op_sd(cur.lo.w, pd, k_val));
                        cur.hi = make_float4(
                            pt_op_sd(cur.hi.x, pd, k_val),
                            pt_op_sd(cur.hi.y, pd, k_val),
                            pt_op_sd(cur.hi.z, pd, k_val),
                            pt_op_sd(cur.hi.w, pd, k_val));
                    }
                    $elif((comb == static_cast<std::uint32_t>(Comb::csg_intersect)) |
                          (comb == static_cast<std::uint32_t>(Comb::csg_sintersect))) {
                        cur = pt8_intersect(cur, pd);
                    };
                };
                j += 1u;
            };
            return pt8_min_phase(cur);
        }};
        fn.set_name("phasetree_eval_brim_slice");
        return fn;
    });
    return slice_fn(p_query, op_buf, op_offset, start_i, end_i, gp0, gp1, gp2);
}

[[nodiscard]] PhaseTreeEval eval_phasetree_ops_full(
    Expr<luisa::float3> local_p,
    const Buffer<PhaseTreeOpGpu> &ops,
    Expr<luisa::uint> op_offset,
    Expr<luisa::uint> op_count) noexcept {
    const auto eval_callable = core::device::record_once([]() noexcept {
        Callable fn{[](Float3 p, BufferVar<PhaseTreeOpGpu> op_buf,
                       UInt offset, UInt count, Float4 &out_lo, Float4 &out_hi,
                       Float2 &out_sculpt, UInt4 &out_meta) noexcept {
            using Op = scene::PhaseTreeOpCode;
            using Comb = scene::PhaseTreeCombineOp;

            Phase8 cur = pt8_inf();
            Phase8 st0 = pt8_inf();
            Phase8 st1 = pt8_inf();
            Int sp = 0;

            UInt mirror_mask = 0u;
            Float3 mirror_pivot = make_float3(0.0f);
            Float polar_cnt = 0.0f;
            Float3 polar_center = make_float3(0.0f);
            Float polar_rad_off = 0.0f;
            Float polar_phase = 0.0f;
            Float3 p_work = p;
            Float3 q_xf = p;
            Float xf_sc = 1.0f;
            Bool xf_active = false;
            Float3 xf_pos = make_float3(0.0f);
            Float3 xf_rot = make_float3(0.0f);
            Float3 xf_scale = make_float3(1.0f);
            Bool brim_active = false;
            UInt brim_start_i = 0u;
            Float4 brim_p0 = make_float4(0.0f);
            Float4 brim_p1 = make_float4(0.0f);
            Float4 brim_p2 = make_float4(0.0f);
            Float skip_lb = kPtInf;
            Float sculpt_depth = 0.0f;
            Float glaze_thickness = 0.0f;
            UInt glaze_phase = kPtEmptyPhase;
            UInt groove_first_op = 0u;
            UInt groove_op_count = 0u;
            UInt groove_total_knots = 0u;
            Bool fracture_active = false;
            UInt fracture_hdr_op = 0u;
            UInt fracture_bisque_phase = 3u;

            UInt i = 0u;
            $while(i < count) {
                const Var<PhaseTreeOpGpu> op = op_buf.read(offset + i);
                const UInt code = op.meta.x;

                $if(code == static_cast<std::uint32_t>(Op::pt_bound_skip)) {
                    const Float d_bnd = length(p_work - op.p0.xyz()) - op.p0.w;
                    const Float skip_pad = max(op.p1.x, 0.04f);
                    const UInt skip_cnt = op.meta.w;
                    $if((d_bnd > skip_pad) & (skip_cnt > 0u)) {
                        skip_lb = min(skip_lb, d_bnd);
                        i += skip_cnt + 1u;
                        $continue;
                    };
                }
                $elif(code == static_cast<std::uint32_t>(Op::symmetry_mirror)) {
                    mirror_mask = op.meta.w;
                    mirror_pivot = op.p0.xyz();
                }
                $elif(code == static_cast<std::uint32_t>(Op::polar_repeat)) {
                    polar_cnt = op.p1.w;
                    polar_center = op.p0.xyz();
                    polar_rad_off = op.p2.x;
                    polar_phase = op.p2.y;
                }
                $elif(code == static_cast<std::uint32_t>(Op::local_xform)) {
                    $if(op.meta.w != 0u) {
                        xf_active = true;
                        xf_pos = op.p0.xyz();
                        xf_rot = op.p1.xyz();
                        xf_scale = max(abs(op.p2.xyz()), make_float3(0.05f));
                        q_xf = pt_rot_inv_euler(p_work - xf_pos, xf_rot) / xf_scale;
                        xf_sc = min(xf_scale.x, min(xf_scale.y, xf_scale.z));
                    }
                    $else {
                        xf_active = false;
                        q_xf = p_work;
                        xf_sc = 1.0f;
                    };
                }
                $elif(code == static_cast<std::uint32_t>(Op::asym_warp)) {
                    const Float seed = op.p0.w;
                    const Float3 amp = op.p1.xyz();
                    const Float freq = max(op.p1.w, 1.0f);
                    const Float w1 = sin(p_work.x * freq + seed) *
                                     cos(p_work.y * (freq * 0.88f) - seed * 0.7f) *
                                     sin(p_work.z * (freq * 1.07f) + seed * 1.3f);
                    const Float w2 = sin((p_work.x + p_work.z) * (freq * 1.65f) + seed) *
                                     cos((p_work.y - p_work.x) * (freq * 1.45f));
                    const Float disp = w1 * amp.x + w2 * amp.y + (sin(p_work.y * freq * 0.7f + seed) * amp.z);
                    cur.lo += disp;
                    cur.hi += disp;
                }
                $elif(code == static_cast<std::uint32_t>(Op::clay_round)) {
                    cur.lo -= op.p0.w;
                    cur.hi -= op.p0.w;
                }
                $elif(code == static_cast<std::uint32_t>(Op::sculpt_brim_gesture)) {
                    $if(op.meta.w != 0u) {
                        const Bool has_amp = (abs(op.p1.x) + abs(op.p1.y) + abs(op.p2.x)) > 1.0e-8f;
                        $if(has_amp) {
                            brim_active = true;
                            brim_start_i = i + 1u;
                            brim_p0 = op.p0;
                            brim_p1 = op.p1;
                            brim_p2 = op.p2;
                            p_work = pt_brim_inverse(p, brim_p0, brim_p1, brim_p2);
                            $if(xf_active) {
                                q_xf = pt_rot_inv_euler(p_work - xf_pos, xf_rot) / xf_scale;
                            }
                            $else {
                                q_xf = p_work;
                            };
                        };
                    }
                    $else {
                        $if(brim_active) {
                            p_work = p;
                            $if(xf_active) {
                                q_xf = pt_rot_inv_euler(p - xf_pos, xf_rot) / xf_scale;
                            }
                            $else {
                                q_xf = p;
                            };
                            const Float rd = length(p.xz());
                            const Float r0 = brim_p0.x;
                            const Float r_in = brim_p0.y;
                            const Float arc_r = max(brim_p0.w, 1.0e-4f);
                            const Float sign_s = select(1.0f, brim_p2.y, abs(brim_p2.y) > 0.5f);
                            const Float theta = atan2(p.x, p.z);
                            const Float s_arc = sign_s * r0 * pt_wrap_angle(theta - brim_p0.z);
                            const Float max_u = max(1.0f, abs(brim_p1.z) + max(brim_p1.w, 1.0e-4f));
                            const Float s_lim = arc_r * max_u;
                            const Float wr_eik = smoothstep(r_in - 0.022f, r_in - 0.006f, rd);
                            const Float ws_eik = 1.0f - smoothstep(s_lim + 0.006f, s_lim + 0.022f, abs(s_arc));
                            const Float w_eik = wr_eik * ws_eik;
                            $if(w_eik > 1.0e-5f) {
                                const Float d_raw = pt8_min_phase(cur);
                                const Float lip_b = max(brim_p2.z, 1.0f);
                                Float inv_scale = 1.0f / lip_b;
                                $if(abs(d_raw) < 0.022f) {
                                    // 2-pass midpoint Eikonal with a single rolled call site (avoids SPIR-V bloat!)
                                    const Float eps = 2.0e-4f;
                                    Float3 probe_p = p;
                                    Float3 grad = make_float3(0.0f);
                                    $for(pass, 2u) {
                                        Float3 gsum = make_float3(0.0f);
                                        $for(tap, 4u) {
                                            const Float sx = select(-1.0f, 1.0f, (tap == 0u) | (tap == 3u));
                                            const Float sy = select(-1.0f, 1.0f, (tap == 2u) | (tap == 3u));
                                            const Float sz = select(-1.0f, 1.0f, (tap == 1u) | (tap == 3u));
                                            const Float3 kv = make_float3(sx, sy, sz);
                                            const Float gv = eval_brim_slice_min_phase(
                                                probe_p + kv * eps, op_buf, offset, brim_start_i, i,
                                                brim_p0, brim_p1, brim_p2);
                                            gsum += kv * gv;
                                        };
                                        grad = gsum * (0.25f / eps);
                                        $if(pass == 0u) {
                                            const Float gn0_sq = max(dot(grad, grad), 0.0625f);
                                            probe_p = p - (0.5f * d_raw / gn0_sq) * grad;
                                        };
                                    };
                                    inv_scale = 1.0f / max(length(grad), 0.25f);
                                };
                                const Float final_s = lerp(1.0f, inv_scale, w_eik);
                                const Float4 slo = select(make_float4(1.0f), make_float4(final_s), cur.lo < 100.0f);
                                const Float4 shi = select(make_float4(1.0f), make_float4(final_s), cur.hi < 100.0f);
                                cur.lo = cur.lo * slo;
                                cur.hi = cur.hi * shi;
                            };
                            brim_active = false;
                        };
                    };
                }
                $elif(code == static_cast<std::uint32_t>(Op::sculpt_groove_ring)) {
                    $if(groove_op_count == 0u) {
                        groove_first_op = i;
                        groove_total_knots = (op.meta.w >> 16u) & 0xFFFFu;
                    };
                    groove_op_count += 1u;
                }
                $elif(code == static_cast<std::uint32_t>(Op::sculpt_glaze_fracture)) {
                    $if((op.meta.w & (1u << 31u)) != 0u) {
                        fracture_active = true;
                        fracture_hdr_op = i;
                        fracture_bisque_phase = op.meta.z & 7u;
                        i += op.meta.y + 1u;
                        $continue;
                    };
                }
                $elif(code == static_cast<std::uint32_t>(Op::sculpt_paint_patch)) {
                    $if((op.meta.w & (1u << 31u)) != 0u) {
                        const UInt paint_ph = op.meta.w & 7u;
                        const Float d_sub = pt8_min_phase(cur);
                        const Float d_paint = eval_paint_patch_sdf(p_work, d_sub, op_buf, offset + i);
                        cur = pt8_over_single(cur, d_paint, paint_ph);
                        i += op.meta.y + 1u;
                        $continue;
                    };
                }
                $elif(code == static_cast<std::uint32_t>(Op::sculpt_press)) {
                    const Float3 r = p - op.p0.xyz();
                    const Float3 n = op.p1.xyz();
                    const Float w = dot(r, n);
                    const Float rho = length(r - n * w);
                    const Float rad = max(op.p0.w, 1.0e-4f);
                    const Float q = min(rho / rad, 1.0f);
                    const Float s = 1.0f - q * q;
                    const Float k_rad = s * s * s;
                    const Float h_flat = max(op.p2.x, 0.008f);
                    const Float h_fall = max(op.p2.y, 0.004f);
                    const Float wn_t = clamp((abs(w) - h_flat) / h_fall, 0.0f, 1.0f);
                    const Float w_n = 1.0f - wn_t * wn_t * (3.0f - 2.0f * wn_t);
                    const Float press_d = max(op.p1.w, 0.0f) * k_rad * w_n;
                    cur.lo += press_d;
                    cur.hi += press_d;
                    sculpt_depth += press_d;
                }
                $elif(code == static_cast<std::uint32_t>(Op::pt_layered)) {
                    const Float base_t = max(op.p0.w, 0.003f);
                    const Float pool_ratio = max(op.p1.x, 0.0f);
                    const Float pool_cap = op.p1.y;
                    Float pool_add = sculpt_depth * pool_ratio;
                    $if(pool_cap > 0.0f) {
                        pool_add = min(pool_add, pool_cap);
                    };
                    const Float local_t = base_t + pool_add;
                    glaze_thickness = local_t;
                    glaze_phase = op.meta.w & 7u;
                    cur = pt8_layered(cur, local_t, glaze_phase);
                }
                $elif(code == static_cast<std::uint32_t>(Op::pt_smooth_layered)) {
                    const Float base_t = max(op.p0.w, 0.003f);
                    const Float pool_ratio = max(op.p1.x, 0.0f);
                    const Float pool_cap = op.p1.y;
                    Float pool_add = sculpt_depth * pool_ratio;
                    $if(pool_cap > 0.0f) {
                        pool_add = min(pool_add, pool_cap);
                    };
                    const Float local_t = base_t + pool_add;
                    glaze_thickness = local_t;
                    glaze_phase = op.meta.w & 7u;
                    cur = pt8_smooth_layered(cur, local_t, max(op.p2.w, 0.005f), glaze_phase);
                }
                $elif(code == static_cast<std::uint32_t>(Op::pt_shrink)) {
                    cur = pt8_shrink(cur, op.p0.w);
                }
                $elif(code == static_cast<std::uint32_t>(Op::pt_remove)) {
                    cur = pt8_remove(cur, op.meta.w & 7u);
                }
                $elif(code == static_cast<std::uint32_t>(Op::pt_interface)) {
                    cur = pt8_interface_pair(cur, op.meta.w & 7u, (op.meta.w >> 4u) & 7u, max(op.p0.w, 0.004f));
                }
                $elif(code == static_cast<std::uint32_t>(Op::pt_push)) {
                    $if(sp == 0) { st0 = cur; }
                    $else { st1 = cur; };
                    sp = min(sp + 1, 2);
                    cur = pt8_inf();
                }
                $elif(code == static_cast<std::uint32_t>(Op::pt_pop_over)) {
                    sp = max(sp - 1, 0);
                    Phase8 parent = pt8_inf();
                    $if(sp == 0) { parent = st0; }
                    $else { parent = st1; };
                    cur = pt8_over(parent, cur);
                }
                $elif(code == static_cast<std::uint32_t>(Op::pt_pop_under)) {
                    sp = max(sp - 1, 0);
                    Phase8 parent = pt8_inf();
                    $if(sp == 0) { parent = st0; }
                    $else { parent = st1; };
                    cur = pt8_under(parent, cur);
                }
                $elif(code == static_cast<std::uint32_t>(Op::pt_voronoi_chip)) {
                    const UInt ph_a = op.meta.w & 7u;
                    const UInt ph_b = (op.meta.w >> 4u) & 7u;
                    const Float3 qp = q_xf;
                    const Float sc_v = xf_sc;
                    const Float rad = op.p0.w;
                    const Float vmode = op.p1.w;

                    Float d_reg = select(-10.0f, (length(qp - op.p0.xyz()) - rad) * sc_v, rad > 1.0e-3f);
                    $if(op.p2.w > op.p2.z + 1.0e-3f) {
                        const Float d_yb = max(op.p2.z - qp.y, qp.y - op.p2.w) * sc_v;
                        d_reg = max(d_reg, d_yb);
                    };
                    const Bool is_change = ((vmode >= 0.5f) & (vmode < 1.5f)) | (vmode >= 2.5f);
                    Float frac_alpha = 0.0f;
                    Float frac_d = 1.0e4f;
                    $if(fracture_active) {
                        const Float d_bis = pt8_get(cur, fracture_bisque_phase);
                        const Float2 fr = eval_glaze_fracture_patch(
                            p_work, d_bis, glaze_thickness, op_buf, offset + fracture_hdr_op);
                        frac_alpha = fr.x;
                        frac_d = fr.y;
                    };
                    const Float cur_da = pt8_get(cur, ph_a);
                    Bool need_noise = ((d_reg < 0.0f) | (cur_da < -d_reg)) & (frac_alpha < 0.9999f);
                    $if(is_change) {
                        need_noise = need_noise | (d_reg < pt8_get(cur, ph_b));
                    };
                    $if(need_noise | (frac_alpha > 0.0f)) {
                        Float d_mask = d_reg;
                        $if(need_noise) {
                            const Float v_scale = max(op.p1.x, 0.5f);
                            const Float thresh = max(op.p1.y, 0.02f);
                            const Float seed = op.p1.z;
                            const Float warp_amp = max(op.p2.x, 0.0f);
                            const Float warp_freq = select(2.3f, op.p2.y, op.p2.y > 0.05f);
                            Float3 vp = qp * v_scale + make_float3(seed * 1.37f, seed * 0.73f, -seed * 1.11f);
                            $if(warp_amp > 1.0e-4f) {
                                const Float3 wp_in = vp * warp_freq;
                                const Float3 wv = make_float3(
                                    pt_fbm2(wp_in + make_float3(1.7f, 9.2f, 3.4f)) - 0.5f,
                                    pt_fbm2(wp_in + make_float3(8.3f, 2.8f, 6.1f)) - 0.5f,
                                    pt_fbm2(wp_in + make_float3(4.5f, 7.1f, 2.2f)) - 0.5f);
                                vp += wv * (warp_amp * 2.0f);
                            };
                            $if(vmode >= 1.5f) {
                                const Float n_fl = pt_fbm3(vp);
                                const Float lip_div = v_scale * (1.75f + warp_amp * warp_freq * 1.55f);
                                const Float d_flake = ((n_fl - thresh) / lip_div) * sc_v;
                                d_mask = max(d_flake, d_reg);
                            }
                            $elif(vmode >= 0.5f) {
                                const Float3 v = pt_voronoi3_edge(vp);
                                const Float d_vein = ((v.y - thresh) / (v_scale * (1.0f + warp_amp * warp_freq))) * sc_v;
                                d_mask = max(d_vein, d_reg);
                            }
                            $else {
                                const Float3 v = pt_voronoi3_edge(vp);
                                const Float edge_d = (v.y * 0.5f) / (v_scale * (1.0f + warp_amp * warp_freq));
                                const Float d_cell = select(edge_d, -edge_d, v.z < thresh) * sc_v;
                                d_mask = max(d_cell, d_reg);
                            };
                        };
                        $if(frac_alpha > 0.0f) {
                            d_mask = select(lerp(d_mask, frac_d, frac_alpha), frac_d, frac_alpha >= 0.9999f);
                        };
                        $if((vmode >= 2.5f) | ((vmode >= 0.5f) & (vmode < 1.5f))) {
                            cur = pt8_change(cur, d_mask, ph_a, ph_b);
                        }
                        $else {
                            cur = pt8_phase_difference(cur, d_mask, ph_a);
                        };
                    };
                    fracture_active = false;
                }
                $elif(code == static_cast<std::uint32_t>(Op::pt_drip_mask)) {
                    const UInt ph_a = op.meta.w & 7u;
                    const Float3 qp = q_xf;
                    const Float3 rel = qp - op.p0.xyz();
                    const Float rad_fade = smoothstep(0.015f, 0.085f, length(rel.xz()));
                    const Float ang = atan2(rel.z, rel.x);
                    const Float freq = max(op.p1.y, 2.0f);
                    const Float seed = op.p1.z;
                    const Float drip_wave = op.p0.w + op.p1.x * rad_fade *
                        (sin(ang * freq + seed) +
                         sin(ang * (freq * 2.0f) - seed * 1.4f) * 0.45f +
                         cos(ang * (freq * 3.0f) + seed * 0.7f) * 0.22f);
                    const Float d_remove = (qp.y - drip_wave) * 0.65f * xf_sc;
                    cur = pt8_phase_difference(cur, select(-d_remove, d_remove, op.p1.w >= 0.0f), ph_a);
                }
                $else {
                    Float3 q = q_xf;
                    Float scale_corr = xf_sc;
                    $if(mirror_mask != 0u) {
                        Float3 mp = q - mirror_pivot;
                        $if((mirror_mask & 1u) != 0u) { mp.x = abs(mp.x); };
                        $if((mirror_mask & 2u) != 0u) { mp.y = abs(mp.y); };
                        $if((mirror_mask & 4u) != 0u) { mp.z = abs(mp.z); };
                        q = mp + mirror_pivot;
                    };
                    $if(polar_cnt >= 2.0f) {
                        const Float3 pp = q - polar_center;
                        const Float sector = 6.2831853f / polar_cnt;
                        const Float ang = atan2(pp.z, pp.x) - polar_phase;
                        const Float snapped = floor(ang / sector + 0.5f) * sector + polar_phase;
                        const Float ca = cos(snapped);
                        const Float sa = sin(snapped);
                        q = make_float3(pp.x * ca + pp.z * sa - polar_rad_off,
                                        pp.y,
                                        -pp.x * sa + pp.z * ca);
                        scale_corr *= 0.72f;
                    };

                    const Float pd = eval_primitive(code, q, op.p0, op.p1, op.p2, op.meta.w) * scale_corr;
                    UInt comb = op.meta.y;
                    $if(code == static_cast<std::uint32_t>(Op::thumb_indent)) {
                        comb = static_cast<std::uint32_t>(Comb::csg_smax);
                    };
                    const UInt ph = op.meta.w & 7u;
                    const UInt ph2 = (op.meta.w >> 4u) & 7u;
                    const Float k_val = max(op.p2.w, 0.004f);

                    $if((comb == static_cast<std::uint32_t>(Comb::csg_union)) |
                        (comb == static_cast<std::uint32_t>(Comb::pt_over))) {
                        cur = pt8_over_single(cur, pd, ph);
                    }
                    $elif(comb == static_cast<std::uint32_t>(Comb::pt_under)) {
                        cur = pt8_under_single(cur, pd, ph);
                    }
                    $elif((comb == static_cast<std::uint32_t>(Comb::csg_smin)) |
                          (comb == static_cast<std::uint32_t>(Comb::pt_phase_smooth_over))) {
                        cur = pt8_phase_smooth_over(cur, pd, ph, k_val);
                    }
                    $elif(comb == static_cast<std::uint32_t>(Comb::pt_contact_smooth)) {
                        const UInt c_q = (op.meta.w >> 8u) & 0xFFu;
                        const Float c_ratio = select(0.5f, clamp(cast<float>(c_q) * (1.0f / 255.0f), 0.15f, 0.85f), c_q > 0u);
                        cur = pt8_contact_smooth_into(cur, pd, ph, k_val, c_ratio);
                    }
                    $elif(comb == static_cast<std::uint32_t>(Comb::csg_subtract)) {
                        cur = pt8_difference(cur, pd);
                    }
                    $elif(comb == static_cast<std::uint32_t>(Comb::csg_smax)) {
                        cur.lo = make_float4(
                            pt_op_sd(cur.lo.x, pd, k_val),
                            pt_op_sd(cur.lo.y, pd, k_val),
                            pt_op_sd(cur.lo.z, pd, k_val),
                            pt_op_sd(cur.lo.w, pd, k_val));
                        cur.hi = make_float4(
                            pt_op_sd(cur.hi.x, pd, k_val),
                            pt_op_sd(cur.hi.y, pd, k_val),
                            pt_op_sd(cur.hi.z, pd, k_val),
                            pt_op_sd(cur.hi.w, pd, k_val));
                    }
                    $elif((comb == static_cast<std::uint32_t>(Comb::csg_intersect)) |
                          (comb == static_cast<std::uint32_t>(Comb::csg_sintersect))) {
                        cur = pt8_intersect(cur, pd);
                    }
                    $elif(comb == static_cast<std::uint32_t>(Comb::pt_phase_diff)) {
                        cur = pt8_phase_difference(cur, pd, ph);
                    }
                    $elif(comb == static_cast<std::uint32_t>(Comb::pt_phase_intersect)) {
                        cur = pt8_phase_intersect(cur, pd, ph);
                    }
                    $elif(comb == static_cast<std::uint32_t>(Comb::pt_change)) {
                        cur = pt8_change(cur, pd, ph, ph2);
                    }
                    $elif(comb == static_cast<std::uint32_t>(Comb::pt_thin_shell)) {
                        const UInt th_q = (op.meta.w >> 8u) & 0xFFu;
                        const Float wall_t = select(max(k_val, 0.012f), cast<float>(th_q) * 0.002f, th_q > 0u);
                        const UInt inner_ph = select(ph2, UInt{kPtEmptyPhase}, ((op.meta.w >> 4u) & 0xFu) >= 8u);
                        cur = pt8_over(cur, pt8_thin_shell(pd, wall_t, ph, inner_ph));
                    }
                    $elif(comb == static_cast<std::uint32_t>(Comb::csg_chamfer_union)) {
                        cur = pt8_phase_smooth_over(cur, pd, ph, k_val * 0.65f);
                    };
                };
                i += 1u;
            };

            const Float cur_min = pt8_min_phase(cur);
            $if(skip_lb < cur_min) {
                cur.lo.x = min(cur.lo.x, skip_lb);
            };
            out_lo = cur.lo;
            out_hi = cur.hi;
            out_sculpt = make_float2(sculpt_depth, glaze_thickness);
            out_meta = make_uint4(glaze_phase, groove_first_op, groove_op_count, groove_total_knots);
        }};
        fn.set_name("phasetree_eval_ops");
        return fn;
    });

    Float4 lo;
    Float4 hi;
    Float2 sculpt;
    UInt4 meta;
    eval_callable(local_p, ops, op_offset, op_count, lo, hi, sculpt, meta);
    return {
        .phases = {.lo = lo, .hi = hi},
        .sculpt_depth = sculpt.x,
        .glaze_thickness = sculpt.y,
        .glaze_phase = meta.x,
        .groove_first_op = meta.y,
        .groove_op_count = meta.z,
        .groove_total_knots = meta.w};
}

[[nodiscard]] Phase8 eval_phasetree_ops(
    Expr<luisa::float3> local_p,
    const Buffer<PhaseTreeOpGpu> &ops,
    Expr<luisa::uint> op_offset,
    Expr<luisa::uint> op_count) noexcept {
    return eval_phasetree_ops_full(local_p, ops, op_offset, op_count).phases;
}

} // namespace

PhaseTreeIntersection intersect_phasetree(
    const Buffer<PhaseTreeHeaderGpu> &headers,
    const Buffer<PhaseTreeOpGpu> &ops,
    Expr<luisa::uint> header_index,
    const Var<luisa::compute::Ray> &object_ray) noexcept {
    const Var<PhaseTreeHeaderGpu> header = headers->read(header_index);
    const Float3 bmin = header.bounds_min_eps.xyz();
    const Float3 bmax = header.bounds_max_neps.xyz();
    const Float surf_eps = max(header.bounds_min_eps.w, 1.0e-6f);
    const UInt op_offset = header.op_range_steps.x;
    const UInt op_count = header.op_range_steps.y;
    const UInt max_steps = header.op_range_steps.z;
    const UInt refine_steps = header.op_range_steps.w;
    const Float relax = clamp(header.step_params.x, 0.05f, 1.0f);

    const Float3 origin = object_ray->origin();
    const Float3 dir = object_ray->direction();
    const Float t_min = object_ray->t_min();
    const Float t_max = object_ray->t_max();

    // Clip object-space ray against local AABB without normalizing `dir` so
    // parameter `t` stays in exact world-ray units.
    Float t_enter = t_min;
    Float t_exit = t_max;
    Bool box_hit = true;
    const auto clip_axis = [&](Expr<float> o, Expr<float> d,
                               Expr<float> lo, Expr<float> hi) noexcept {
        $if(abs(d) < 1.0e-12f) {
            box_hit &= (o >= lo) & (o <= hi);
        }
        $else {
            const Float inv = 1.0f / d;
            const Float a = (lo - o) * inv;
            const Float b = (hi - o) * inv;
            t_enter = max(t_enter, min(a, b));
            t_exit = min(t_exit, max(a, b));
        };
    };
    clip_axis(origin.x, dir.x, bmin.x, bmax.x);
    clip_axis(origin.y, dir.y, bmin.y, bmax.y);
    clip_axis(origin.z, dir.z, bmin.z, bmax.z);
    box_hit &= (t_enter <= t_exit) & (t_exit >= t_min);

    PhaseTreeIntersection result{};
    $if(box_hit) {
        const Float dir_len = length(dir);
        $if(dir_len > 1.0e-8f) {
            const Float inv_dir_len = 1.0f / dir_len;
            const Float3 d_unit = dir * inv_dir_len;
            const Float s_enter = t_enter * dir_len;
            const Float s_exit = t_exit * dir_len;

            const Phase8 v_start = eval_phasetree_ops(
                origin + d_unit * s_enter, ops, op_offset, op_count);
            const Float d_start = pt8_min_phase(v_start);

            $if(d_start < -surf_eps * 0.5f) {
                // Interior ray start inside phase `m_in`: march along the exact
                // 1-Lipschitz distance `-v[m_in]` until crossing `v[m_in] == 0`
                // (either exiting to air or crossing into an adjacent solid phase).
                result.started_inside = true;
                const UInt m_in = pt8_min_index(v_start);
                Float s = s_enter;
                Float s_prev = s_enter;
                Float f_cur = d_start;
                Float f_prev = d_start;
                UInt step = 0u;
                $while(step < max_steps) {
                    const Float step_d = max((-f_cur) * relax, surf_eps * 0.5f);
                    s_prev = s;
                    f_prev = f_cur;
                    s += step_d;
                    const Float s_eval = min(s, s_exit);
                    const Phase8 v = eval_phasetree_ops(
                        origin + d_unit * s_eval, ops, op_offset, op_count);
                    f_cur = pt8_get(v, m_in);
                    $if(f_cur >= -surf_eps) {
                        Float s_lo = s_prev;
                        Float s_hi = select(s_eval, min(s_eval + surf_eps * 2.0f, s_exit), f_cur < 0.0f);
                        $if((s_hi > s_lo) & (f_prev < 0.0f)) {
                            $for(r, refine_steps) {
                                static_cast<void>(r);
                                const Float s_mid = 0.5f * (s_lo + s_hi);
                                const Phase8 vm = eval_phasetree_ops(
                                    origin + d_unit * s_mid, ops, op_offset, op_count);
                                const Float fm = pt8_get(vm, m_in);
                                $if(fm >= 0.0f) { s_hi = s_mid; }
                                $else { s_lo = s_mid; };
                            };
                        };
                        const Float t_hit = 0.5f * (s_lo + s_hi) * inv_dir_len;
                        $if((t_hit >= t_min) & (t_hit <= t_max)) {
                            result.valid = true;
                            result.distance = t_hit;
                        };
                        $break;
                    };
                    $if(s >= s_exit) { $break; };
                    step += 1u;
                };
            }
            $else {
                // Exterior start (air). Guard against immediate grazing self-hit
                // when an outgoing bounce ray begins right near the surface moving away.
                Float s = s_enter;
                Float s_prev = s_enter;
                Float d_cur = d_start;
                Float d_prev = d_start;
                $if(d_cur <= surf_eps * 1.5f) {
                    const Float probe_s = min(s_enter + surf_eps * 2.5f, s_exit);
                    const Float d_ahead = pt8_min_phase(eval_phasetree_ops(
                        origin + d_unit * probe_s, ops, op_offset, op_count));
                    $if(d_ahead > d_cur) {
                        s = probe_s;
                        s_prev = probe_s;
                        d_cur = d_ahead;
                        d_prev = d_ahead;
                    };
                };

                UInt step = 0u;
                $while(step < max_steps) {
                    $if(d_cur <= surf_eps) {
                        Float s_hit = s;
                        $if((s > s_prev) & (d_prev > 0.0f)) {
                            Float s_lo = s_prev;
                            Float s_hi = s;
                            $for(r, refine_steps) {
                                static_cast<void>(r);
                                const Float s_mid = 0.5f * (s_lo + s_hi);
                                const Float dm = pt8_min_phase(eval_phasetree_ops(
                                    origin + d_unit * s_mid, ops, op_offset, op_count));
                                $if(dm <= 0.0f) { s_hi = s_mid; }
                                $else { s_lo = s_mid; };
                            };
                            s_hit = 0.5f * (s_lo + s_hi);
                        };
                        const Float t_hit = s_hit * inv_dir_len;
                        $if((t_hit >= t_min) & (t_hit <= t_max)) {
                            result.valid = true;
                            result.distance = t_hit;
                        };
                        $break;
                    };
                    const Float receding_floor = select(
                        surf_eps * 0.5f,
                        max(surf_eps * 4.0f, 3.0e-4f),
                        (step > 2u) & (d_cur > d_prev));
                    s_prev = s;
                    d_prev = d_cur;
                    s += max(d_cur * relax, receding_floor);
                    $if(s > s_exit) { $break; };
                    d_cur = pt8_min_phase(eval_phasetree_ops(
                        origin + d_unit * s, ops, op_offset, op_count));
                    step += 1u;
                };
            };
        };
    };
    return result;
}

PhaseTreeSurfaceSample evaluate_phasetree_surface(
    const Buffer<PhaseTreeHeaderGpu> &headers,
    const Buffer<PhaseTreeOpGpu> &ops,
    Expr<luisa::uint> header_index,
    const Var<luisa::compute::Ray> &object_ray,
    Expr<float> committed_distance) noexcept {
    const Var<PhaseTreeHeaderGpu> header = headers->read(header_index);
    const Float surf_eps = max(header.bounds_min_eps.w, 1.0e-6f);
    const Float norm_eps = max(header.bounds_max_neps.w, 1.0e-5f);
    const UInt op_offset = header.op_range_steps.x;
    const UInt op_count = header.op_range_steps.y;

    const Float3 origin = object_ray->origin();
    const Float3 dir = object_ray->direction();
    const Float dir_len = max(length(dir), 1.0e-8f);
    const Float3 d_unit = dir / dir_len;
    const Float3 p_hit = origin + dir * committed_distance;

    const PhaseTreeEval hit_eval = eval_phasetree_ops_full(p_hit, ops, op_offset, op_count);
    const Phase8 v_hit = hit_eval.phases;
    const Top2Phases top = pt8_top2(v_hit);

    // Probe immediately before and after the interface along the ray direction
    // to classify outer (incident) and inner (transmitted) phases cleanly for
    // both exterior and interior ray hits.
    const Float probe = max(surf_eps * 4.0f, 3.5e-4f);
    const Phase8 v_before = eval_phasetree_ops(p_hit - d_unit * probe, ops, op_offset, op_count);
    const Phase8 v_after = eval_phasetree_ops(p_hit + d_unit * probe, ops, op_offset, op_count);
    const UInt ph_before = pt8_active_phase(v_before);
    const UInt ph_after = pt8_active_phase(v_after);

    const Bool from_air = ph_before == kPtEmptyPhase;
    const Bool to_air = ph_after == kPtEmptyPhase;
    // Choose the solid phase whose single-phase level set defines this boundary:
    //  - Air -> Solid: inner solid phase (fallback top.m0)
    //  - Solid -> Air: exiting solid phase (ph_before, fallback top.m0)
    //  - Solid A -> Solid B: entering solid phase (ph_after, fallback top.m0)
    UInt mat_phase = top.m0;
    $if(from_air & (!to_air)) {
        mat_phase = ph_after;
    }
    $elif((!from_air) & to_air) {
        mat_phase = ph_before;
    }
    $elif((!from_air) & (!to_air)) {
        mat_phase = ph_after;
    };

    // Exact 4-tap tetrahedral single-phase gradient in a rolled loop (ZERO cross-phase bleeding, compact SPIR-V)
    Float3 raw_n = make_float3(0.0f);
    $for(tap, 4u) {
        const Float sx = select(-1.0f, 1.0f, (tap == 0u) | (tap == 3u));
        const Float sy = select(-1.0f, 1.0f, (tap == 2u) | (tap == 3u));
        const Float sz = select(-1.0f, 1.0f, (tap == 1u) | (tap == 3u));
        const Float3 kv = make_float3(sx, sy, sz);
        const Float gv = pt8_get(eval_phasetree_ops(p_hit + kv * norm_eps, ops, op_offset, op_count), mat_phase);
        raw_n += kv * gv;
    };
    const Float n_len2 = dot(raw_n, raw_n);
    const Float3 safe_n = select(-d_unit, raw_n / sqrt(max(n_len2, 1.0e-16f)), n_len2 > 1.0e-16f);

    // Distance to nearest neighboring phase boundary (drives glaze-chip kiln patina
    // and ceramic edge-pooling in Cycles SVM shader graphs!).
    const Float proximity = max(top.d1 - top.d0, 0.0f);

    const Float active_glaze_t = select(
        0.0f, hit_eval.glaze_thickness,
        (hit_eval.glaze_phase < kPtMaxPhases) & (mat_phase == hit_eval.glaze_phase));

    // Experiment 03B: independent crown-brim root-groove concave depth field
    // evaluated from pre-sampled radial cross-section lip chords on the unglazed bisque.
    Float groove_depth = 0.0f;
    $if((hit_eval.groove_op_count > 0u) & (hit_eval.groove_total_knots >= 3u)) {
        const Float3 p_b = p_hit - active_glaze_t * safe_n;
        const Float r_b = length(p_b.xz());
        $if(r_b > 1.0e-5f) {
            constexpr float kTwoPi = 6.28318530718f;
            const Float theta_raw = atan2(p_b.x, p_b.z);
            const Float theta_pos = select(theta_raw, theta_raw + kTwoPi, theta_raw < 0.0f);
            const Float n_f = cast<float>(hit_eval.groove_total_knots);
            const Float u_k = (theta_pos / kTwoPi) * n_f;
            const UInt k0 = min(cast<uint>(floor(u_k)), hit_eval.groove_total_knots - 1u);
            const UInt k1 = select(k0 + 1u, 0u, k0 + 1u >= hit_eval.groove_total_knots);
            const Float ft = clamp(u_k - floor(u_k), 0.0f, 1.0f);

            const auto read_knot = [&](Expr<uint> idx) noexcept -> Float4 {
                const UInt op_idx = hit_eval.groove_first_op + (idx / 3u);
                const UInt lane = idx - (idx / 3u) * 3u;
                const Var<PhaseTreeOpGpu> gop = ops->read(op_offset + op_idx);
                return select(select(gop.p0, gop.p1, lane == 1u), gop.p2, lane == 2u);
            };
            const Float4 kn0 = read_knot(k0);
            const Float4 kn1 = read_knot(k1);
            $if((kn0.x > 0.0f) & (kn1.x > 0.0f)) {
                const Float4 lip = lerp(kn0, kn1, ft);
                const Float2 p_in = make_float2(lip.x, lip.y);
                const Float2 p_out = make_float2(lip.z, lip.w);
                const Float2 v = p_out - p_in;
                const Float v2 = max(dot(v, v), 1.0e-8f);
                const Float vlen = sqrt(v2);
                const Float2 q_ry = make_float2(r_b, p_b.y);
                const Float t_c = dot(q_ry - p_in, v) / v2;
                const Float2 n_ch = make_float2(-v.y, v.x) / vlen;
                const Float d_perp = -dot(q_ry - p_in, n_ch);
                $if((t_c >= 0.0f) & (t_c <= 1.0f) & (d_perp > 0.0f) & (d_perp < 0.045f)) {
                    const Float2 mid_ry = q_ry + n_ch * (0.5f * d_perp);
                    const Float r_sc = mid_ry.x / r_b;
                    const Float3 p_mid = make_float3(p_b.x * r_sc, mid_ry.y, p_b.z * r_sc);
                    const Phase8 v_mid = eval_phasetree_ops(p_mid, ops, op_offset, op_count);
                    const Var<PhaseTreeOpGpu> g0 = ops->read(op_offset + hit_eval.groove_first_op);
                    const UInt bisque_ph = g0.meta.z & 7u;
                    const Float d_bisque_mid = pt8_get(v_mid, bisque_ph);
                    $if(d_bisque_mid > 0.0f) {
                        groove_depth = d_perp;
                    };
                };
            };
        };
    };

    return {
        .object_position = p_hit,
        .object_normal = safe_n,
        .outer_phase = ph_before,
        .inner_phase = ph_after,
        .material_phase = mat_phase,
        .phase_proximity = proximity,
        .sculpt_depth = hit_eval.sculpt_depth,
        .glaze_thickness = active_glaze_t,
        .groove_depth = groove_depth};
}

} // namespace psycles::render::detail
