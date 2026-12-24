#include "options.h"

#ifdef PSYCLES_HAS_PTEX
#include <Ptexture.h>
#include <psycles/compiler/graph/core_nodes.h>
#include <psycles/render/sensors/projection.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <mutex>
#include <sstream>
#include <thread>
#include <unordered_map>

namespace psycles::apps::usd {

struct ParityCpuTri {
    Vec3f v0{};
    Vec3f v1{};
    Vec3f v2{};
    Vec2f uv0{};
    Vec2f uv1{};
    Vec2f uv2{};
    std::uint32_t ptex_face_id{};
    std::uint8_t sub_tri{};
    std::int32_t ptex_asset_idx{-1};
};

struct ParityBvhNode {
    Vec3f bmin{1e30f, 1e30f, 1e30f};
    Vec3f bmax{-1e30f, -1e30f, -1e30f};
    std::uint32_t left{};
    std::uint32_t right{};
    std::uint32_t first_tri{};
    std::uint32_t tri_count{};
};

[[nodiscard]] bool run_ptex_parity_verification(
    const SceneSnapshot &snap,
    const CameraDesc &cam,
    const CliArgs &args,
    const PassImage *combined_pass,
    const PassImage *ng_pass) {
    if (combined_pass == nullptr || ng_pass == nullptr) {
        std::cerr << "ERROR: --verify-ptex-parity requires Combined and GeometricNormal passes.\n";
        return false;
    }
    const std::uint32_t full_w = args.width;
    const std::uint32_t full_h = args.height;
    const CropRect roi =
        args.crop.value_or(CropRect{.x = 0u, .y = 0u, .w = full_w, .h = full_h});
    const std::uint32_t out_w = combined_pass->extent.width;
    const std::uint32_t out_h = combined_pass->extent.height;
    if (out_w != roi.w || out_h != roi.h) {
        std::cerr << "ERROR: Parity image dimension mismatch.\n";
        return false;
    }

    // Collect Ptex asset paths in snapshot order.
    std::vector<std::string> ptex_paths;
    std::unordered_map<std::uint64_t, std::int32_t> img_to_ptex;
    for (const auto &[iid, img] : snap.images) {
        if ((img.source_format == "ptex" ||
             std::filesystem::path{img.source_path}.extension() == ".ptx") &&
            !img.source_path.empty()) {
            const auto idx = static_cast<std::int32_t>(ptex_paths.size());
            ptex_paths.push_back(img.source_path);
            img_to_ptex.emplace(iid.value, idx);
        }
    }
    if (ptex_paths.empty()) {
        std::cerr << "ERROR: No Ptex images in SceneSnapshot for --verify-ptex-parity.\n";
        return false;
    }

    // Map each material ID to its primary Ptex asset (if any).
    std::unordered_map<std::uint64_t, std::int32_t> mat_to_ptex;
    for (const auto &[mid, mat] : snap.materials) {
        std::int32_t found = -1;
        for (const auto &node : mat.shader.nodes()) {
            if (node.type == psycles::compiler::node_type::image_texture) {
                if (const auto pit = node.properties.find("Image");
                    pit != node.properties.end()) {
                    if (const auto *u =
                            std::get_if<std::uint64_t>(&pit->second.value)) {
                        if (const auto it = img_to_ptex.find(*u);
                            it != img_to_ptex.end()) {
                            found = it->second;
                            break;
                        }
                    }
                }
            }
        }
        mat_to_ptex.emplace(mid.value, found);
    }

    auto xform_pt = [](const Mat4f &mat, const Vec3f &p) noexcept -> Vec3f {
        const auto &m = mat.elements;
        return {
            m[0] * p.x + m[4] * p.y + m[8] * p.z + m[12],
            m[1] * p.x + m[5] * p.y + m[9] * p.z + m[13],
            m[2] * p.x + m[6] * p.y + m[10] * p.z + m[14]};
    };

    std::vector<ParityCpuTri> tris;
    for (const auto &[iid, inst] : snap.instances) {
        (void)iid;
        if (inst.hidden_in_primary_tlas) {
            continue;
        }
        const auto git = snap.geometries.find(inst.geometry);
        if (git == snap.geometries.end()) {
            continue;
        }
        const auto &mesh = git->second;
        const bool has_fid =
            mesh.triangle_ptex_face_id.size() == mesh.triangles.size();
        const bool has_fdata =
            mesh.triangle_ptex_face_data.size() == mesh.triangles.size();
        const bool has_uv =
            mesh.ptex_uv.domain == MeshAttributeDomain::corner &&
            mesh.ptex_uv.values.size() == mesh.triangles.size() * 3u;
        if ((!has_fid && !has_fdata) || !has_uv) {
            continue;
        }
        for (std::size_t t = 0u; t < mesh.triangles.size(); ++t) {
            const auto &idx = mesh.triangles[t];
            if (idx[0] >= mesh.positions.size() ||
                idx[1] >= mesh.positions.size() ||
                idx[2] >= mesh.positions.size()) {
                continue;
            }
            const std::uint32_t mslot =
                t < mesh.triangle_material_slots.size()
                    ? mesh.triangle_material_slots[t]
                    : 0u;
            std::int32_t ptex_idx = 0;
            if (mslot < mesh.material_slots.size()) {
                const auto mid = mesh.material_slots[mslot];
                if (const auto mit = mat_to_ptex.find(mid.value);
                    mit != mat_to_ptex.end()) {
                    ptex_idx = mit->second;
                }
            }
            if (ptex_idx < 0) {
                continue;
            }
            const std::uint32_t fid =
                has_fid ? mesh.triangle_ptex_face_id[t]
                        : (mesh.triangle_ptex_face_data[t] >> 1u);
            const std::uint8_t sub_tri =
                has_fdata ? static_cast<std::uint8_t>(
                                mesh.triangle_ptex_face_data[t] & 1u)
                          : static_cast<std::uint8_t>(t & 1u);
            tris.push_back(ParityCpuTri{
                .v0 = xform_pt(inst.transform, mesh.positions[idx[0]]),
                .v1 = xform_pt(inst.transform, mesh.positions[idx[1]]),
                .v2 = xform_pt(inst.transform, mesh.positions[idx[2]]),
                .uv0 = mesh.ptex_uv.values[t * 3u + 0u],
                .uv1 = mesh.ptex_uv.values[t * 3u + 1u],
                .uv2 = mesh.ptex_uv.values[t * 3u + 2u],
                .ptex_face_id = fid,
                .sub_tri = sub_tri,
                .ptex_asset_idx = ptex_idx});
        }
    }
    if (tris.empty()) {
        std::cerr << "ERROR: No Ptex-mapped triangles found for --verify-ptex-parity.\n";
        return false;
    }

    std::vector<std::uint32_t> tri_indices(tris.size());
    for (std::uint32_t i = 0u; i < tris.size(); ++i) {
        tri_indices[i] = i;
    }
    std::vector<ParityBvhNode> bvh;
    bvh.reserve(tris.size() * 2u);
    auto build_bvh = [&](auto &self, std::uint32_t begin, std::uint32_t end) -> std::uint32_t {
        const std::uint32_t node_idx = static_cast<std::uint32_t>(bvh.size());
        bvh.emplace_back();
        Vec3f bmin{1e30f, 1e30f, 1e30f}, bmax{-1e30f, -1e30f, -1e30f};
        Vec3f cmin{1e30f, 1e30f, 1e30f}, cmax{-1e30f, -1e30f, -1e30f};
        for (std::uint32_t i = begin; i < end; ++i) {
            const auto &tr = tris[tri_indices[i]];
            for (const Vec3f &v : {tr.v0, tr.v1, tr.v2}) {
                bmin.x = std::min(bmin.x, v.x); bmin.y = std::min(bmin.y, v.y); bmin.z = std::min(bmin.z, v.z);
                bmax.x = std::max(bmax.x, v.x); bmax.y = std::max(bmax.y, v.y); bmax.z = std::max(bmax.z, v.z);
            }
            const Vec3f c{
                (tr.v0.x + tr.v1.x + tr.v2.x) * (1.0f / 3.0f),
                (tr.v0.y + tr.v1.y + tr.v2.y) * (1.0f / 3.0f),
                (tr.v0.z + tr.v1.z + tr.v2.z) * (1.0f / 3.0f)};
            cmin.x = std::min(cmin.x, c.x); cmin.y = std::min(cmin.y, c.y); cmin.z = std::min(cmin.z, c.z);
            cmax.x = std::max(cmax.x, c.x); cmax.y = std::max(cmax.y, c.y); cmax.z = std::max(cmax.z, c.z);
        }
        bvh[node_idx].bmin = bmin;
        bvh[node_idx].bmax = bmax;
        const std::uint32_t count = end - begin;
        if (count <= 8u) {
            bvh[node_idx].first_tri = begin;
            bvh[node_idx].tri_count = count;
            return node_idx;
        }
        const float ex = cmax.x - cmin.x;
        const float ey = cmax.y - cmin.y;
        const float ez = cmax.z - cmin.z;
        const int axis = (ex >= ey && ex >= ez) ? 0 : ((ey >= ez) ? 1 : 2);
        const std::uint32_t mid = begin + count / 2u;
        std::nth_element(
            tri_indices.begin() + begin,
            tri_indices.begin() + mid,
            tri_indices.begin() + end,
            [&](std::uint32_t a, std::uint32_t b) {
                const auto &ta = tris[a];
                const auto &tb = tris[b];
                auto ca = [&](const ParityCpuTri &t) {
                    if (axis == 0) return t.v0.x + t.v1.x + t.v2.x;
                    if (axis == 1) return t.v0.y + t.v1.y + t.v2.y;
                    return t.v0.z + t.v1.z + t.v2.z;
                };
                return ca(ta) < ca(tb);
            });
        const std::uint32_t left = self(self, begin, mid);
        const std::uint32_t right = self(self, mid, end);
        bvh[node_idx].left = left;
        bvh[node_idx].right = right;
        return node_idx;
    };
    static_cast<void>(build_bvh(build_bvh, 0u, static_cast<std::uint32_t>(tri_indices.size())));

    Ptex::PtexCache *ptex_cache = Ptex::PtexCache::create(64, 512ull << 20, false);
    if (ptex_cache == nullptr) {
        std::cerr << "ERROR: Failed to create PtexCache for --verify-ptex-parity.\n";
        return false;
    }
    struct PtexCleanup {
        Ptex::PtexCache *cache;
        ~PtexCleanup() {
            if (cache != nullptr) cache->release();
        }
    } ptex_cleanup{ptex_cache};
    std::atomic<bool> ptex_open_failed{false};
    std::mutex ptex_err_mutex;
    std::string ptex_err_msg;

    const auto proj = psycles::render::sensors::make_projection(cam, full_w, full_h);
    Mat4f c2w = cam.transform;
    for (int i = 0; i < 4; ++i) c2w.elements[8 + i] = -c2w.elements[8 + i];

    auto norm3 = [](const Vec3f &v) noexcept -> Vec3f {
        const float l2 = v.x * v.x + v.y * v.y + v.z * v.z;
        const float inv = (l2 > 0.0f) ? (1.0f / std::sqrt(l2)) : 0.0f;
        return {v.x * inv, v.y * inv, v.z * inv};
    };
    auto len3 = [](const Vec3f &v) noexcept -> float {
        return std::sqrt(v.x * v.x + v.y * v.y + v.z * v.z);
    };
    auto dot3 = [](const Vec3f &a, const Vec3f &b) noexcept -> float {
        return a.x * b.x + a.y * b.y + a.z * b.z;
    };
    auto cross3 = [](const Vec3f &a, const Vec3f &b) noexcept -> Vec3f {
        return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
    };
    auto xform_persp = [](const Mat4f &m, const Vec3f &v) noexcept -> Vec3f {
        const auto &e = m.elements;
        auto drow = [&](int r) {
            return v.x * e[0 + r] + v.y * e[4 + r] + v.z * e[8 + r] + e[12 + r];
        };
        const float w = drow(3);
        if (w == 0.0f) return {};
        return {drow(0) / w, drow(1) / w, drow(2) / w};
    };
    auto xform_dir = [](const Mat4f &m, const Vec3f &v) noexcept -> Vec3f {
        const auto &e = m.elements;
        return {
            v.x * e[0] + v.y * e[4] + v.z * e[8],
            v.x * e[1] + v.y * e[5] + v.z * e[9],
            v.x * e[2] + v.y * e[6] + v.z * e[10]};
    };

    const bool apply_gamma = args.albedo_only && !args.raw_ptex_only;
    constexpr float kComposedInvGamma = 1.0f / 0.45454547f;
    auto xform_color = [&](const Vec3f &c) noexcept -> Vec3f {
        if (!apply_gamma) return c;
        return {
            std::pow(std::max(c.x, 0.0f), kComposedInvGamma),
            std::pow(std::max(c.y, 0.0f), kComposedInvGamma),
            std::pow(std::max(c.z, 0.0f), kComposedInvGamma)};
    };

    const std::size_t npix = static_cast<std::size_t>(out_w) * out_h;
    std::vector<float> ref_mipmatched_rgba(npix * 4u, 0.0f);
    std::vector<float> ref_filter_rgba(npix * 4u, 0.0f);
    std::vector<std::uint8_t> boundary_mask_rgb(npix * 3u, 0u);
    std::vector<std::uint8_t> diff_mip_rgb(npix * 3u, 0u);
    std::vector<std::uint8_t> diff_filt_rgb(npix * 3u, 0u);

    struct PixelClassInfo {
        bool valid_hit{false};
        bool pos_matched{false};
        bool is_boundary{false};
        bool is_diag{false};
        std::uint8_t sub_tri{};
        std::uint32_t mip_selected{};
    };
    std::vector<PixelClassInfo> pix_info(npix);

    auto eval_openptex_mipmatched =
        [&](Ptex::PtexTexture *tx, std::uint32_t fid, float u, float v,
            float du_dx, float dv_dx, float du_dy, float dv_dy,
            std::uint32_t &out_mip0) -> Vec3f {
        const Ptex::FaceInfo fi = tx->getFaceInfo(static_cast<int>(fid));
        const int nfaces = tx->numFaces();
        const int nch = std::max(tx->numChannels(), 1);
        const Ptex::BorderMode u_bm = tx->uBorderMode();
        const Ptex::BorderMode v_bm = tx->vBorderMode();
        auto read_px = [&](int f_i, std::uint8_t ul2, std::uint8_t vl2,
                           int x, int y, int hop, auto &self_fn) -> Vec3f {
            const int w = 1 << ul2;
            const int h = 1 << vl2;
            if (x >= 0 && x < w && y >= 0 && y < h) {
                std::array<float, 4> ch_vals{};
                tx->getPixel(f_i, x, y, ch_vals.data(), 0, std::min(nch, 4),
                             Ptex::Res(static_cast<int8_t>(ul2), static_cast<int8_t>(vl2)));
                if (nch == 1) return {ch_vals[0], ch_vals[0], ch_vals[0]};
                if (nch == 2) return {ch_vals[0], ch_vals[0], ch_vals[0]};
                return {ch_vals[0], ch_vals[1], ch_vals[2]};
            }
            if (hop >= 2) {
                return self_fn(f_i, ul2, vl2, std::clamp(x, 0, w - 1),
                               std::clamp(y, 0, h - 1), hop, self_fn);
            }
            const Ptex::FaceInfo cfi = tx->getFaceInfo(f_i);
            const bool xo = (x < 0 || x >= w);
            const bool yo = (y < 0 || y >= h);
            const bool both = xo && yo;
            auto step_e = [&](bool cx_flag) -> Vec3f {
                Ptex::EdgeId eid = Ptex::e_bottom;
                int depth = 0, self_e_l2 = 0;
                float s = 0.0f;
                if (cx_flag) {
                    self_e_l2 = static_cast<int>(vl2);
                    if (x < 0) {
                        eid = Ptex::e_left;
                        depth = -1 - x;
                        s = 1.0f - (static_cast<float>(y) + 0.5f) / static_cast<float>(h);
                    } else {
                        eid = Ptex::e_right;
                        depth = x - w;
                        s = (static_cast<float>(y) + 0.5f) / static_cast<float>(h);
                    }
                } else {
                    self_e_l2 = static_cast<int>(ul2);
                    if (y < 0) {
                        eid = Ptex::e_bottom;
                        depth = -1 - y;
                        s = (static_cast<float>(x) + 0.5f) / static_cast<float>(w);
                    } else {
                        eid = Ptex::e_top;
                        depth = y - h;
                        s = 1.0f - (static_cast<float>(x) + 0.5f) / static_cast<float>(w);
                    }
                }
                int nf = cfi.adjface(eid);
                if (nf < 0 || nf >= nfaces) {
                    const auto bm =
                        (eid == Ptex::e_left || eid == Ptex::e_right) ? u_bm : v_bm;
                    if (bm == Ptex::m_black) return {0.0f, 0.0f, 0.0f};
                    int cx = x, cy = y;
                    if (bm == Ptex::m_periodic) {
                        cx = ((cx % w) + w) % w;
                        cy = ((cy % h) + h) % h;
                    } else {
                        cx = std::clamp(cx, 0, w - 1);
                        cy = std::clamp(cy, 0, h - 1);
                    }
                    return self_fn(f_i, ul2, vl2, cx, cy, hop + 1, self_fn);
                }
                const Ptex::EdgeId ae = cfi.adjedge(eid);
                Ptex::FaceInfo nfi = tx->getFaceInfo(nf);
                float s_adj = 1.0f - s;
                if (!cfi.isSubface() && nfi.isSubface()) {
                    if (s < 0.5f) {
                        s_adj = 1.0f - s * 2.0f;
                    } else {
                        const int nf2 = nfi.adjface((static_cast<int>(ae) + 3) & 3);
                        if (nf2 >= 0 && nf2 < nfaces) {
                            nf = nf2;
                            nfi = tx->getFaceInfo(nf);
                        }
                        s_adj = 1.0f - (s - 0.5f) * 2.0f;
                    }
                    self_e_l2 = std::max(0, self_e_l2 - 1);
                }
                const int nf_e_l2 = (ae == Ptex::e_bottom || ae == Ptex::e_top)
                                        ? static_cast<int>(nfi.res.ulog2)
                                        : static_cast<int>(nfi.res.vlog2);
                const int sh = std::max(0, nf_e_l2 - self_e_l2);
                const auto nul2 = static_cast<std::uint8_t>(std::clamp<int>(nfi.res.ulog2 - sh, 0, 16));
                const auto nvl2 = static_cast<std::uint8_t>(std::clamp<int>(nfi.res.vlog2 - sh, 0, 16));
                const int wn = 1 << nul2, hn = 1 << nvl2;
                const int dx = std::clamp(depth, 0, wn - 1);
                const int dy = std::clamp(depth, 0, hn - 1);
                int nx = 0, ny = 0;
                switch (ae) {
                    case Ptex::e_bottom:
                        nx = static_cast<int>(std::floor(s_adj * wn));
                        ny = dy;
                        if (!both) nx = std::clamp(nx, 0, wn - 1);
                        break;
                    case Ptex::e_right:
                        nx = wn - 1 - dx;
                        ny = static_cast<int>(std::floor(s_adj * hn));
                        if (!both) ny = std::clamp(ny, 0, hn - 1);
                        break;
                    case Ptex::e_top:
                        nx = static_cast<int>(std::floor((1.0f - s_adj) * wn));
                        ny = hn - 1 - dy;
                        if (!both) nx = std::clamp(nx, 0, wn - 1);
                        break;
                    case Ptex::e_left:
                        nx = dx;
                        ny = static_cast<int>(std::floor((1.0f - s_adj) * hn));
                        if (!both) ny = std::clamp(ny, 0, hn - 1);
                        break;
                }
                return self_fn(nf, nul2, nvl2, nx, ny, hop + 1, self_fn);
            };
            if (both) {
                const Vec3f vx = step_e(true);
                const Vec3f vy = step_e(false);
                return {0.5f * (vx.x + vy.x), 0.5f * (vx.y + vy.y), 0.5f * (vx.z + vy.z)};
            }
            return step_e(xo);
        };
        if (fi.isConstant()) {
            out_mip0 = 0u;
            return read_px(static_cast<int>(fid), 0u, 0u, 0, 0, 0, read_px);
        }
        const bool uses_mips = luisa_texture_mip_mode_uses_mipmaps(args.mip_mode);
        const std::uint32_t max_mip =
            uses_mips
                ? static_cast<std::uint32_t>(std::max<int>(fi.res.ulog2, fi.res.vlog2))
                : 0u;
        const std::uint32_t eff_aniso =
            (args.mip_mode == LuisaTextureMipMode::anisotropic)
                ? std::max(args.ptex_max_aniso, 1u)
                : 1u;
        float lod = 0.0f;
        std::uint32_t tap_count = 1u;
        float span_u = 0.0f, span_v = 0.0f;
        if (uses_mips) {
            const float bw = static_cast<float>(1 << fi.res.ulog2);
            const float bh = static_cast<float>(1 << fi.res.vlog2);
            const float tx_x = du_dx * bw, tx_y = dv_dx * bh;
            const float ty_x = du_dy * bw, ty_y = dv_dy * bh;
            if (std::isfinite(tx_x) && std::isfinite(tx_y) &&
                std::isfinite(ty_x) && std::isfinite(ty_y)) {
                const float m_uu = tx_x * tx_x + ty_x * ty_x;
                const float m_uv = tx_x * tx_y + ty_x * ty_y;
                const float m_vv = tx_y * tx_y + ty_y * ty_y;
                const float half_tr = 0.5f * (m_uu + m_vv);
                const float half_diff = 0.5f * (m_uu - m_vv);
                const float half_disc = std::sqrt(std::max(half_diff * half_diff + m_uv * m_uv, 0.0f));
                const float lambda_max = std::max(half_tr + half_disc, 0.0f);
                const float lambda_min = std::max(half_tr - half_disc, 0.0f);
                const float r_major = std::sqrt(lambda_max);
                const float r_minor = std::sqrt(lambda_min);
                const float denom_minor = std::max(r_minor, 1.0f);
                const float clamped_aniso = std::clamp(
                    r_major / std::max(denom_minor, 1.0e-12f),
                    1.0f, static_cast<float>(eff_aniso));
                const bool multi_tap =
                    (eff_aniso > 1u) && (clamped_aniso > 1.05f) && (r_major > 1.0f);
                tap_count = multi_tap
                    ? std::clamp(static_cast<std::uint32_t>(std::ceil(clamped_aniso - 1.0e-4f)),
                                 1u, eff_aniso)
                    : 1u;
                const float filter_w = (eff_aniso > 1u)
                    ? std::max(r_minor, r_major / static_cast<float>(std::max(tap_count, 1u)))
                    : r_major;
                if (filter_w > 0.0f && lambda_max > 0.0f && max_mip > 0u) {
                    lod = std::clamp(std::log2(std::max(filter_w, 1.0e-15f)),
                                     0.0f, static_cast<float>(max_mip));
                }
                if (multi_tap) {
                    const float ex = (half_diff >= 0.0f) ? (half_diff + half_disc) : m_uv;
                    const float ey = (half_diff >= 0.0f) ? m_uv : (-half_diff + half_disc);
                    const float el2 = ex * ex + ey * ey;
                    if (el2 > 1.0e-24f) {
                        const float inv_e = 1.0f / std::sqrt(el2);
                        span_u = (ex * inv_e * r_major) / bw;
                        span_v = (ey * inv_e * r_major) / bh;
                    }
                }
            }
        }
        std::uint32_t m0 = 0u, m1 = 0u;
        float frac = 0.0f;
        if (max_mip > 0u) {
            m0 = std::min(static_cast<std::uint32_t>(std::floor(lod)), max_mip);
            m1 = std::min(m0 + 1u, max_mip);
            const float f = std::clamp(lod - static_cast<float>(m0), 0.0f, 1.0f);
            if (f < 1.0e-4f || m0 == m1) {
                m1 = m0;
                frac = 0.0f;
            } else if (f > 1.0f - 1.0e-4f) {
                m0 = m1;
                frac = 0.0f;
            } else {
                frac = f;
            }
        }
        out_mip0 = m0;
        auto sample_mip_bilin = [&](std::uint32_t mip) -> Vec3f {
            const auto ul2 = static_cast<std::uint8_t>(std::max<int>(0, static_cast<int>(fi.res.ulog2) - static_cast<int>(mip)));
            const auto vl2 = static_cast<std::uint8_t>(std::max<int>(0, static_cast<int>(fi.res.vlog2) - static_cast<int>(mip)));
            const float mw_f = static_cast<float>(1 << ul2);
            const float mh_f = static_cast<float>(1 << vl2);
            auto mix3 = [](const Vec3f &a, const Vec3f &b, float t) noexcept -> Vec3f {
                return {a.x + (b.x - a.x) * t, a.y + (b.y - a.y) * t, a.z + (b.z - a.z) * t};
            };
            Vec3f acc{0.0f, 0.0f, 0.0f};
            const float taps_f = static_cast<float>(std::max(tap_count, 1u));
            for (std::uint32_t tap = 0u; tap < tap_count; ++tap) {
                const float t_off = (static_cast<float>(tap) + 0.5f) / taps_f - 0.5f;
                const float tu = std::clamp(u + t_off * span_u, 0.0f, 1.0f);
                const float tv = std::clamp(v + t_off * span_v, 0.0f, 1.0f);
                const float px = tu * mw_f - 0.5f;
                const float py = tv * mh_f - 0.5f;
                const int x0 = static_cast<int>(std::floor(px));
                const int y0 = static_cast<int>(std::floor(py));
                const float wx = px - static_cast<float>(x0);
                const float wy = py - static_cast<float>(y0);
                const Vec3f c00 = read_px(static_cast<int>(fid), ul2, vl2, x0, y0, 0, read_px);
                const Vec3f c10 = read_px(static_cast<int>(fid), ul2, vl2, x0 + 1, y0, 0, read_px);
                const Vec3f c01 = read_px(static_cast<int>(fid), ul2, vl2, x0, y0 + 1, 0, read_px);
                const Vec3f c11 = read_px(static_cast<int>(fid), ul2, vl2, x0 + 1, y0 + 1, 0, read_px);
                const Vec3f s = mix3(mix3(c00, c10, wx), mix3(c01, c11, wx), wy);
                acc.x += s.x; acc.y += s.y; acc.z += s.z;
            }
            const float inv_t = 1.0f / taps_f;
            return {acc.x * inv_t, acc.y * inv_t, acc.z * inv_t};
        };
        const Vec3f c0 = sample_mip_bilin(m0);
        if (frac <= 0.0f || m0 == m1) return c0;
        const Vec3f c1 = sample_mip_bilin(m1);
        return {c0.x + (c1.x - c0.x) * frac,
                c0.y + (c1.y - c0.y) * frac,
                c0.z + (c1.z - c0.z) * frac};
    };

    const unsigned nthreads = std::max(1u, std::min(16u, std::thread::hardware_concurrency()));
    std::vector<std::thread> workers;
    workers.reserve(nthreads);
    for (unsigned tid = 0u; tid < nthreads; ++tid) {
        workers.emplace_back([&, tid]() {
            std::vector<std::uint32_t> stack;
            stack.reserve(64u);
            std::int32_t cached_asset_idx = -1;
            Ptex::PtexTexture *cached_tx = nullptr;
            struct WorkerTxCleanup {
                Ptex::PtexTexture **tx;
                ~WorkerTxCleanup() {
                    if (*tx != nullptr) (*tx)->release();
                }
            } worker_tx_cleanup{&cached_tx};
            const std::uint32_t row_begin = (out_h * tid) / nthreads;
            const std::uint32_t row_end = (out_h * (tid + 1u)) / nthreads;
            for (std::uint32_t ry = row_begin; ry < row_end; ++ry) {
                const std::uint32_t py = roi.y + ry;
                const std::uint32_t cycles_y = full_h - 1u - py;
                for (std::uint32_t rx = 0u; rx < out_w; ++rx) {
                    const std::uint32_t px = roi.x + rx;
                    const std::size_t pidx = static_cast<std::size_t>(ry) * out_w + rx;
                    const Vec3f raster{
                        static_cast<float>(px) + 0.5f,
                        static_cast<float>(cycles_y) + 0.5f,
                        0.0f};
                    const Vec3f Pcam = xform_persp(proj.raster_to_camera, raster);
                    const Vec3f center = xform_dir(c2w, Pcam);
                    const Vec3f dir = norm3(center);
                    Vec3f org{c2w.elements[12], c2w.elements[13], c2w.elements[14]};
                    const Vec3f c_dx{center.x + proj.dx.x, center.y + proj.dx.y, center.z + proj.dx.z};
                    const Vec3f c_dy{center.x + proj.dy.x, center.y + proj.dy.y, center.z + proj.dy.z};
                    const Vec3f ndx = norm3(c_dx);
                    const Vec3f ndy = norm3(c_dy);
                    const float dD = 0.5f * (len3({ndx.x - dir.x, ndx.y - dir.y, ndx.z - dir.z}) +
                                             len3({ndy.x - dir.x, ndy.y - dir.y, ndy.z - dir.z}));
                    const Vec3f nPcam = norm3(Pcam);
                    const float z_inv = (nPcam.z != 0.0f) ? (1.0f / nPcam.z) : 1.0f;
                    const float near_t = cam.near_clip * z_inv;
                    org = {org.x + dir.x * near_t, org.y + dir.y * near_t, org.z + dir.z * near_t};
                    const float ray_dP = near_t * dD;
                    const float tmax = (cam.far_clip - cam.near_clip) * z_inv;
                    const Vec3f inv_d{
                        std::abs(dir.x) > 1e-20f ? (1.0f / dir.x) : 1e20f,
                        std::abs(dir.y) > 1e-20f ? (1.0f / dir.y) : 1e20f,
                        std::abs(dir.z) > 1e-20f ? (1.0f / dir.z) : 1e20f};

                    float best_t = tmax;
                    float best_u = 0.0f, best_v = 0.0f;
                    std::uint32_t best_tri = ~0u;

                    auto aabb_hit = [&](const Vec3f &bmin, const Vec3f &bmax) noexcept -> bool {
                        float t0 = 0.0f, t1 = best_t;
                        auto slab = [&](float o, float id, float mn, float mx) noexcept {
                            float a = (mn - o) * id;
                            float b = (mx - o) * id;
                            if (a > b) std::swap(a, b);
                            t0 = std::max(t0, a);
                            t1 = std::min(t1, b);
                        };
                        slab(org.x, inv_d.x, bmin.x, bmax.x);
                        slab(org.y, inv_d.y, bmin.y, bmax.y);
                        slab(org.z, inv_d.z, bmin.z, bmax.z);
                        return t0 <= t1;
                    };

                    stack.clear();
                    stack.push_back(0u);
                    while (!stack.empty()) {
                        const std::uint32_t ni = stack.back();
                        stack.pop_back();
                        const auto &node = bvh[ni];
                        if (!aabb_hit(node.bmin, node.bmax)) continue;
                        if (node.tri_count > 0u) {
                            for (std::uint32_t i = 0u; i < node.tri_count; ++i) {
                                const std::uint32_t ti = tri_indices[node.first_tri + i];
                                const auto &tr = tris[ti];
                                const Vec3f e1{tr.v1.x - tr.v0.x, tr.v1.y - tr.v0.y, tr.v1.z - tr.v0.z};
                                const Vec3f e2{tr.v2.x - tr.v0.x, tr.v2.y - tr.v0.y, tr.v2.z - tr.v0.z};
                                const Vec3f pvec = cross3(dir, e2);
                                const float det = dot3(e1, pvec);
                                if (std::abs(det) < 1e-20f) continue;
                                const float inv_det = 1.0f / det;
                                const Vec3f tvec{org.x - tr.v0.x, org.y - tr.v0.y, org.z - tr.v0.z};
                                const float u = dot3(tvec, pvec) * inv_det;
                                if (u < 0.0f || u > 1.0f) continue;
                                const Vec3f qvec = cross3(tvec, e1);
                                const float v = dot3(dir, qvec) * inv_det;
                                if (v < 0.0f || u + v > 1.0f) continue;
                                const float t = dot3(e2, qvec) * inv_det;
                                if (t > 0.0f && t < best_t) {
                                    best_t = t;
                                    best_u = u;
                                    best_v = v;
                                    best_tri = ti;
                                }
                            }
                        } else {
                            stack.push_back(node.left);
                            stack.push_back(node.right);
                        }
                    }

                    if (best_tri == ~0u) {
                        continue;
                    }
                    const auto &tr = tris[best_tri];
                    const float b0 = 1.0f - best_u - best_v;

                    Vec3f dPdu{tr.v1.x - tr.v0.x, tr.v1.y - tr.v0.y, tr.v1.z - tr.v0.z};
                    Vec3f dPdv{tr.v2.x - tr.v0.x, tr.v2.y - tr.v0.y, tr.v2.z - tr.v0.z};
                    Vec3f Ng = norm3(cross3(dPdu, dPdv));
                    if (dot3(Ng, Vec3f{-dir.x, -dir.y, -dir.z}) < 0.0f) {
                        Ng = {-Ng.x, -Ng.y, -Ng.z};
                        dPdu = {-dPdu.x, -dPdu.y, -dPdu.z};
                        dPdv = {-dPdv.x, -dPdv.y, -dPdv.z};
                    }
                    const Vec3f gpu_ng{
                        ng_pass->pixels[pidx * ng_pass->channels + 0u],
                        ng_pass->pixels[pidx * ng_pass->channels + 1u],
                        ng_pass->pixels[pidx * ng_pass->channels + 2u]};
                    const float gpu_ng_len = len3(gpu_ng);

                    pix_info[pidx].valid_hit = true;
                    pix_info[pidx].pos_matched =
                        (gpu_ng_len > 0.5f &&
                         std::abs(dot3(Ng, gpu_ng)) / gpu_ng_len > 0.98f);
                    pix_info[pidx].sub_tri = tr.sub_tri;
                    const float p_u = b0 * tr.uv0.x + best_u * tr.uv1.x + best_v * tr.uv2.x;
                    const float p_v = b0 * tr.uv0.y + best_u * tr.uv1.y + best_v * tr.uv2.y;

                    // Derive independent face-UV derivatives from neighboring primary
                    // rays (px+-0.5, py) and (px, py+-0.5) intersected against the
                    // triangle's geometric plane, rather than using Cycles' compact sd_dP.
                    const Vec3f e1_w{tr.v1.x - tr.v0.x, tr.v1.y - tr.v0.y, tr.v1.z - tr.v0.z};
                    const Vec3f e2_w{tr.v2.x - tr.v0.x, tr.v2.y - tr.v0.y, tr.v2.z - tr.v0.z};
                    const Vec3f ng_raw = cross3(e1_w, e2_w);
                    const float ng_raw_len2 = dot3(ng_raw, ng_raw);
                    const float center_denom = dot3(dir, ng_raw);
                    const Vec3f base_org{c2w.elements[12], c2w.elements[13], c2w.elements[14]};
                    auto cast_neighbor_ray = [&](float r_x, float r_cy, Vec3f &no, Vec3f &nd) noexcept {
                        const Vec3f pc = xform_persp(proj.raster_to_camera, Vec3f{r_x, r_cy, 0.0f});
                        if (cam.projection == CameraProjection::orthographic) {
                            const Vec3f po = xform_dir(c2w, Vec3f{pc.x, pc.y, pc.z + cam.near_clip});
                            no = {base_org.x + po.x, base_org.y + po.y, base_org.z + po.z};
                            nd = norm3(xform_dir(c2w, Vec3f{0.0f, 0.0f, 1.0f}));
                        } else {
                            nd = norm3(xform_dir(c2w, pc));
                            const Vec3f np = norm3(pc);
                            const float zi = (np.z != 0.0f) ? (1.0f / np.z) : 1.0f;
                            const float nt = cam.near_clip * zi;
                            no = {base_org.x + nd.x * nt, base_org.y + nd.y * nt, base_org.z + nd.z * nt};
                        }
                    };
                    auto intersect_neighbor_uv = [&](float off_x, float off_cy, Vec2f &out_uv) noexcept -> bool {
                        if (ng_raw_len2 <= 1.0e-24f) return false;
                        Vec3f no{}, nd{};
                        cast_neighbor_ray(raster.x + off_x, raster.y + off_cy, no, nd);
                        const float denom = dot3(nd, ng_raw);
                        if (denom * center_denom <= 0.0f ||
                            std::abs(denom) <= 1.0e-12f * std::sqrt(ng_raw_len2)) {
                            return false;
                        }
                        const Vec3f ro{tr.v0.x - no.x, tr.v0.y - no.y, tr.v0.z - no.z};
                        const float tp = dot3(ro, ng_raw) / denom;
                        if (!std::isfinite(tp) || tp <= 0.0f) return false;
                        const Vec3f ph{no.x + tp * nd.x, no.y + tp * nd.y, no.z + tp * nd.z};
                        const Vec3f dl{ph.x - tr.v0.x, ph.y - tr.v0.y, ph.z - tr.v0.z};
                        const float inv_n2 = 1.0f / ng_raw_len2;
                        const float ub = dot3(cross3(dl, e2_w), ng_raw) * inv_n2;
                        const float vb = dot3(cross3(e1_w, dl), ng_raw) * inv_n2;
                        const float wb = 1.0f - ub - vb;
                        out_uv = {wb * tr.uv0.x + ub * tr.uv1.x + vb * tr.uv2.x,
                                  wb * tr.uv0.y + ub * tr.uv1.y + vb * tr.uv2.y};
                        return std::isfinite(out_uv.x) && std::isfinite(out_uv.y);
                    };
                    float pu_dx = 0.0f, pv_dx = 0.0f, pu_dy = 0.0f, pv_dy = 0.0f;
                    Vec2f uv_xm{}, uv_xp{}, uv_ym{}, uv_yp{};
                    const bool ok_xm = intersect_neighbor_uv(-0.5f, 0.0f, uv_xm);
                    const bool ok_xp = intersect_neighbor_uv(+0.5f, 0.0f, uv_xp);
                    if (ok_xm && ok_xp) {
                        pu_dx = uv_xp.x - uv_xm.x;
                        pv_dx = uv_xp.y - uv_xm.y;
                    } else if (ok_xp) {
                        pu_dx = 2.0f * (uv_xp.x - p_u);
                        pv_dx = 2.0f * (uv_xp.y - p_v);
                    } else if (ok_xm) {
                        pu_dx = 2.0f * (p_u - uv_xm.x);
                        pv_dx = 2.0f * (p_v - uv_xm.y);
                    }
                    const bool ok_ym = intersect_neighbor_uv(0.0f, -0.5f, uv_ym);
                    const bool ok_yp = intersect_neighbor_uv(0.0f, +0.5f, uv_yp);
                    if (ok_ym && ok_yp) {
                        pu_dy = uv_yp.x - uv_ym.x;
                        pv_dy = uv_yp.y - uv_ym.y;
                    } else if (ok_yp) {
                        pu_dy = 2.0f * (uv_yp.x - p_u);
                        pv_dy = 2.0f * (uv_yp.y - p_v);
                    } else if (ok_ym) {
                        pu_dy = 2.0f * (p_u - uv_ym.x);
                        pv_dy = 2.0f * (p_v - uv_ym.y);
                    }
                    if (!((ok_xm || ok_xp) && (ok_ym || ok_yp))) {
                        const float sd_dP = ray_dP + best_t * dD;
                        Vec3f ortho = (Ng.x != Ng.y || Ng.x != Ng.z)
                            ? Vec3f{Ng.z - Ng.y, Ng.x - Ng.z, Ng.y - Ng.x}
                            : Vec3f{Ng.z - Ng.y, Ng.x + Ng.z, -Ng.y - Ng.x};
                        ortho = norm3(ortho);
                        const Vec3f ortho2 = cross3(Ng, ortho);
                        Vec3f dpx{sd_dP * ortho.x, sd_dP * ortho.y, sd_dP * ortho.z};
                        Vec3f dpy{sd_dP * ortho2.x, sd_dP * ortho2.y, sd_dP * ortho2.z};
                        Vec3f pdu = dPdu, pdv = dPdv;
                        const float ax = std::abs(Ng.x), ay = std::abs(Ng.y), az = std::abs(Ng.z);
                        if (az < ax || az < ay) {
                            if (ay < ax || ay < az) {
                                pdu.x = pdu.y; pdv.x = pdv.y; dpx.x = dpx.y; dpy.x = dpy.y;
                            }
                            pdu.y = pdu.z; pdv.y = pdv.z; dpx.y = dpx.z; dpy.y = dpy.z;
                        }
                        float det2 = pdu.x * pdv.y - pdv.x * pdu.y;
                        if (det2 != 0.0f) det2 = 1.0f / det2;
                        const float du_dx = (dpx.x * pdv.y - dpx.y * pdv.x) * det2;
                        const float dv_dx = (dpx.y * pdu.x - dpx.x * pdu.y) * det2;
                        const float du_dy = (dpy.x * pdv.y - dpy.y * pdv.x) * det2;
                        const float dv_dy = (dpy.y * pdu.x - dpy.x * pdu.y) * det2;
                        pu_dx = du_dx * tr.uv1.x + dv_dx * tr.uv2.x - (du_dx + dv_dx) * tr.uv0.x;
                        pv_dx = du_dx * tr.uv1.y + dv_dx * tr.uv2.y - (du_dx + dv_dx) * tr.uv0.y;
                        pu_dy = du_dy * tr.uv1.x + dv_dy * tr.uv2.x - (du_dy + dv_dy) * tr.uv0.x;
                        pv_dy = du_dy * tr.uv1.y + dv_dy * tr.uv2.y - (du_dy + dv_dy) * tr.uv0.y;
                    }

                    if (tr.ptex_asset_idx != cached_asset_idx) {
                        if (cached_tx != nullptr) {
                            cached_tx->release();
                            cached_tx = nullptr;
                        }
                        cached_asset_idx = tr.ptex_asset_idx;
                        if (cached_asset_idx >= 0 &&
                            static_cast<std::size_t>(cached_asset_idx) < ptex_paths.size()) {
                            Ptex::String err;
                            cached_tx = ptex_cache->get(
                                ptex_paths[static_cast<std::size_t>(cached_asset_idx)].c_str(), err);
                            if (cached_tx == nullptr &&
                                !ptex_open_failed.exchange(true, std::memory_order_acq_rel)) {
                                std::lock_guard<std::mutex> lock(ptex_err_mutex);
                                ptex_err_msg = "Failed to open Ptex '" +
                                               ptex_paths[static_cast<std::size_t>(cached_asset_idx)] +
                                               "': " + err.c_str();
                            }
                        }
                    }
                    Ptex::PtexTexture *tx = cached_tx;
                    if (tx == nullptr) {
                        continue;
                    }
                    const Ptex::FaceInfo fi = tx->getFaceInfo(static_cast<int>(tr.ptex_face_id));
                    const int nch = std::max(tx->numChannels(), 1);
                    const float fw = static_cast<float>(1 << fi.res.ulog2);
                    const float fh = static_cast<float>(1 << fi.res.vlog2);
                    const float edge_dist = std::min(
                        std::min(p_u * fw, (1.0f - p_u) * fw),
                        std::min(p_v * fh, (1.0f - p_v) * fh));
                    pix_info[pidx].is_boundary = (edge_dist <= 1.5f);
                    pix_info[pidx].is_diag =
                        (std::abs(p_u - p_v) * std::min(fw, fh) <= 1.5f);
                    if (pix_info[pidx].is_boundary) {
                        boundary_mask_rgb[pidx * 3u + 0u] = 255u;
                        boundary_mask_rgb[pidx * 3u + 1u] = 64u;
                        boundary_mask_rgb[pidx * 3u + 2u] = 64u;
                    } else if (pix_info[pidx].is_diag) {
                        boundary_mask_rgb[pidx * 3u + 0u] = 64u;
                        boundary_mask_rgb[pidx * 3u + 1u] = 200u;
                        boundary_mask_rgb[pidx * 3u + 2u] = 255u;
                    } else {
                        boundary_mask_rgb[pidx * 3u + 0u] = 20u;
                        boundary_mask_rgb[pidx * 3u + 1u] = 40u;
                        boundary_mask_rgb[pidx * 3u + 2u] = 20u;
                    }

                    std::uint32_t mip_sel = 0u;
                    const Vec3f raw_mip = eval_openptex_mipmatched(
                        tx, tr.ptex_face_id, p_u, p_v, pu_dx, pv_dx, pu_dy, pv_dy, mip_sel);
                    pix_info[pidx].mip_selected = mip_sel;

                    std::array<float, 4> filt_vals{};
                    const bool use_fp = luisa_texture_mip_mode_uses_mipmaps(args.mip_mode);
                    const Ptex::PtexFilter::Options fopts(
                        Ptex::PtexFilter::f_bilinear,
                        use_fp,
                        0.0f,
                        false);
                    Ptex::PtexFilter::eval(
                        tx, fopts, filt_vals.data(), 0, std::min(nch, 4),
                        static_cast<int>(tr.ptex_face_id),
                        std::clamp(p_u, 0.0f, 1.0f),
                        std::clamp(p_v, 0.0f, 1.0f),
                        use_fp ? pu_dx : 0.0f,
                        use_fp ? pv_dx : 0.0f,
                        use_fp ? pu_dy : 0.0f,
                        use_fp ? pv_dy : 0.0f);
                    const Vec3f raw_filt =
                        (nch < 3) ? Vec3f{filt_vals[0], filt_vals[0], filt_vals[0]}
                                  : Vec3f{filt_vals[0], filt_vals[1], filt_vals[2]};

                    const Vec3f ref_mip = xform_color(raw_mip);
                    const Vec3f ref_filt = xform_color(raw_filt);
                    ref_mipmatched_rgba[pidx * 4u + 0u] = ref_mip.x;
                    ref_mipmatched_rgba[pidx * 4u + 1u] = ref_mip.y;
                    ref_mipmatched_rgba[pidx * 4u + 2u] = ref_mip.z;
                    ref_mipmatched_rgba[pidx * 4u + 3u] = 1.0f;
                    ref_filter_rgba[pidx * 4u + 0u] = ref_filt.x;
                    ref_filter_rgba[pidx * 4u + 1u] = ref_filt.y;
                    ref_filter_rgba[pidx * 4u + 2u] = ref_filt.z;
                    ref_filter_rgba[pidx * 4u + 3u] = 1.0f;
                }
            }
        });
    }
    for (auto &w : workers) w.join();
    if (ptex_open_failed.load(std::memory_order_acquire)) {
        std::cerr << "ERROR: " << ptex_err_msg << '\n';
        return false;
    }

    struct BucketStats {
        std::size_t count{};
        double sum_sq{};
        double sum_abs{};
        double max_abs{};
        std::size_t worst_px{};
        std::size_t worst_py{};
    };
    auto accum = [](BucketStats &b, double dr, double dg, double db, std::size_t px, std::size_t py) {
        const double m = std::max({std::abs(dr), std::abs(dg), std::abs(db)});
        b.sum_sq += (dr * dr + dg * dg + db * db) / 3.0;
        b.sum_abs += (std::abs(dr) + std::abs(dg) + std::abs(db)) / 3.0;
        if (m >= b.max_abs) {
            b.max_abs = m;
            b.worst_px = px;
            b.worst_py = py;
        }
        ++b.count;
    };

    BucketStats vs_mip_all, vs_mip_interior, vs_mip_bound, vs_mip_sub0, vs_mip_sub1, vs_mip_diag;
    BucketStats vs_filt_all, vs_filt_interior, vs_filt_bound, vs_filt_diag, vs_flat_all;
    std::array<BucketStats, 12> vs_mip_per_level{};
    std::size_t hit_total = 0u, matched_total = 0u, grazing_mismatches = 0u;

    const Vec3f flat_fb = xform_color(Vec3f{0.784f, 0.787f, 0.8f});

    for (std::size_t ry = 0u; ry < out_h; ++ry) {
        for (std::size_t rx = 0u; rx < out_w; ++rx) {
            const std::size_t pidx = ry * out_w + rx;
            const auto &pi = pix_info[pidx];
            if (!pi.valid_hit) continue;
            ++hit_total;
            if (!pi.pos_matched) {
                ++grazing_mismatches;
                continue;
            }
            ++matched_total;
            const float gr = combined_pass->pixels[pidx * 4u + 0u];
            const float gg = combined_pass->pixels[pidx * 4u + 1u];
            const float gb = combined_pass->pixels[pidx * 4u + 2u];
            const float rr = ref_mipmatched_rgba[pidx * 4u + 0u];
            const float rg = ref_mipmatched_rgba[pidx * 4u + 1u];
            const float rb = ref_mipmatched_rgba[pidx * 4u + 2u];
            const float fr = ref_filter_rgba[pidx * 4u + 0u];
            const float fg = ref_filter_rgba[pidx * 4u + 1u];
            const float fb = ref_filter_rgba[pidx * 4u + 2u];

            const double dr = gr - rr, dg = gg - rg, db = gb - rb;
            const double dfr = gr - fr, dfg = gg - fg, dfb = gb - fb;
            accum(vs_mip_all, dr, dg, db, roi.x + rx, roi.y + ry);
            accum(vs_filt_all, dfr, dfg, dfb, roi.x + rx, roi.y + ry);
            accum(vs_flat_all, gr - flat_fb.x, gg - flat_fb.y, gb - flat_fb.z, roi.x + rx, roi.y + ry);
            if (pi.is_boundary) {
                accum(vs_mip_bound, dr, dg, db, roi.x + rx, roi.y + ry);
                accum(vs_filt_bound, dfr, dfg, dfb, roi.x + rx, roi.y + ry);
            } else {
                accum(vs_mip_interior, dr, dg, db, roi.x + rx, roi.y + ry);
                accum(vs_filt_interior, dfr, dfg, dfb, roi.x + rx, roi.y + ry);
            }
            if (pi.sub_tri == 0u) {
                accum(vs_mip_sub0, dr, dg, db, roi.x + rx, roi.y + ry);
            } else {
                accum(vs_mip_sub1, dr, dg, db, roi.x + rx, roi.y + ry);
            }
            if (pi.is_diag) {
                accum(vs_mip_diag, dr, dg, db, roi.x + rx, roi.y + ry);
                accum(vs_filt_diag, dfr, dfg, dfb, roi.x + rx, roi.y + ry);
            }
            if (pi.mip_selected < vs_mip_per_level.size()) {
                accum(vs_mip_per_level[pi.mip_selected], dr, dg, db, roi.x + rx, roi.y + ry);
            }

            diff_mip_rgb[pidx * 3u + 0u] = to_unorm8_clamped(static_cast<float>(std::abs(dr) * 10.0));
            diff_mip_rgb[pidx * 3u + 1u] = to_unorm8_clamped(static_cast<float>(std::abs(dg) * 10.0));
            diff_mip_rgb[pidx * 3u + 2u] = to_unorm8_clamped(static_cast<float>(std::abs(db) * 10.0));
            diff_filt_rgb[pidx * 3u + 0u] = to_unorm8_clamped(static_cast<float>(std::abs(dfr) * 10.0));
            diff_filt_rgb[pidx * 3u + 1u] = to_unorm8_clamped(static_cast<float>(std::abs(dfg) * 10.0));
            diff_filt_rgb[pidx * 3u + 2u] = to_unorm8_clamped(static_cast<float>(std::abs(dfb) * 10.0));
        }
    }

    auto stats_str = [](const char *label, const BucketStats &s) {
        const double rmse = s.count > 0u ? std::sqrt(s.sum_sq / s.count) : 0.0;
        const double mae = s.count > 0u ? (s.sum_abs / s.count) : 0.0;
        std::ostringstream oss;
        oss << std::scientific << std::setprecision(4)
            << label << ": n=" << s.count
            << " rmse=" << rmse << " mean_abs=" << mae
            << " max_abs=" << s.max_abs
            << " (worst=" << s.worst_px << "," << s.worst_py << ")";
        return oss.str();
    };
    std::cout << "PTEX PARITY (" << (args.raw_ptex_only ? "RAW_PTEX" : "ALBEDO_GAMMA")
              << ", mip=" << luisa_texture_mip_mode_name(args.mip_mode)
              << ", max_aniso=" << args.ptex_max_aniso
              << (args.legacy_ptex_lod ? ", legacy_lod=1" : "")
              << ") hits=" << hit_total << " pos_matched=" << matched_total
              << " grazing_skipped=" << grazing_mismatches << '\n'
              << "  " << stats_str("vs_mipmatched_all", vs_mip_all) << '\n'
              << "  " << stats_str("vs_mipmatched_interior", vs_mip_interior) << '\n'
              << "  " << stats_str("vs_mipmatched_boundary", vs_mip_bound) << '\n'
              << "  " << stats_str("vs_mipmatched_subtri0", vs_mip_sub0) << '\n'
              << "  " << stats_str("vs_mipmatched_subtri1", vs_mip_sub1) << '\n'
              << "  " << stats_str("vs_mipmatched_diag", vs_mip_diag) << '\n'
              << "  " << stats_str("vs_ind_ptexfilter_all", vs_filt_all) << '\n'
              << "  " << stats_str("vs_ind_ptexfilter_interior", vs_filt_interior) << '\n'
              << "  " << stats_str("vs_ind_ptexfilter_boundary", vs_filt_bound) << '\n'
              << "  " << stats_str("vs_ind_ptexfilter_diag", vs_filt_diag) << '\n'
              << "  " << stats_str("vs_flat_fallback_all", vs_flat_all) << '\n';
    for (std::size_t m = 0u; m < vs_mip_per_level.size(); ++m) {
        if (vs_mip_per_level[m].count > 0u) {
            std::string lbl = "mip" + std::to_string(m);
            std::cout << "  " << stats_str(lbl.c_str(), vs_mip_per_level[m]) << '\n';
        }
    }

    const auto &dir = args.verify_ptex_parity_dir;
    std::filesystem::create_directories(dir);
    PassImage mip_ref_img{
        .pass = PassRequest{.kind = PassKind::combined, .name = "OpenPtexMipMatched", .channels = 4u},
        .extent = combined_pass->extent,
        .channels = 4u,
        .pixels = std::move(ref_mipmatched_rgba)};
    PassImage filt_ref_img{
        .pass = PassRequest{.kind = PassKind::combined, .name = "OpenPtexFilterEval", .channels = 4u},
        .extent = combined_pass->extent,
        .channels = 4u,
        .pixels = std::move(ref_filter_rgba)};
    std::string io_err;
    const DisplayTransformOptions d_opts{
        .exposure_stops = 0.0f, .apply_aces_tonemap = false, .apply_srgb_transfer = true};
    PassImage ind_filt_ref_img = filt_ref_img;
    if (!write_multilayer_exr(std::vector<PassImage>{*combined_pass}, dir / "gpu_combined.exr", "ViewLayer", &io_err) ||
        !write_tonemapped_png(*combined_pass, dir / "gpu_combined.png", d_opts, &io_err) ||
        !write_multilayer_exr(std::vector<PassImage>{mip_ref_img}, dir / "openptex_mipmatched_ref.exr", "ViewLayer", &io_err) ||
        !write_tonemapped_png(mip_ref_img, dir / "openptex_mipmatched_ref.png", d_opts, &io_err) ||
        !write_multilayer_exr(std::vector<PassImage>{filt_ref_img}, dir / "openptex_filter_ref.exr", "ViewLayer", &io_err) ||
        !write_tonemapped_png(filt_ref_img, dir / "openptex_filter_ref.png", d_opts, &io_err) ||
        !write_multilayer_exr(std::vector<PassImage>{ind_filt_ref_img}, dir / "openptex_independent_filter_ref.exr", "ViewLayer", &io_err) ||
        !write_tonemapped_png(ind_filt_ref_img, dir / "openptex_independent_filter_ref.png", d_opts, &io_err) ||
        !write_rgb8_png(out_w, out_h, diff_mip_rgb, dir / "diff_gpu_vs_openptex_10x.png", &io_err) ||
        !write_rgb8_png(out_w, out_h, diff_filt_rgb, dir / "diff_gpu_vs_filter_10x.png", &io_err) ||
        !write_rgb8_png(out_w, out_h, diff_filt_rgb, dir / "diff_gpu_vs_ind_filter_10x.png", &io_err) ||
        !write_rgb8_png(out_w, out_h, boundary_mask_rgb, dir / "ptex_face_boundary_mask.png", &io_err)) {
        std::cerr << "ERROR writing parity outputs in '" << dir.string() << "': " << io_err << '\n';
        return false;
    }

    for (const char *json_name : {"parity_report.json", "ptex_parity_summary.json"}) {
        std::ofstream jf(dir / json_name);
        if (!jf) continue;
        auto write_json_b = [&](const char *k, const BucketStats &s, bool comma) {
            const double rmse = s.count > 0u ? std::sqrt(s.sum_sq / s.count) : 0.0;
            const double mae = s.count > 0u ? (s.sum_abs / s.count) : 0.0;
            jf << "  \"" << k << "\": {\"count\": " << s.count
               << ", \"rmse\": " << rmse << ", \"mean_abs\": " << mae
               << ", \"max_abs\": " << s.max_abs
               << ", \"worst_px\": " << s.worst_px << ", \"worst_py\": " << s.worst_py << "}"
               << (comma ? "," : "") << '\n';
        };
        jf << "{\n"
           << "  \"mode\": \"" << (args.raw_ptex_only ? "raw_ptex" : "albedo_gamma") << "\",\n"
           << "  \"mip_mode\": \"" << luisa_texture_mip_mode_name(args.mip_mode) << "\",\n"
           << "  \"ptex_max_aniso\": " << args.ptex_max_aniso << ",\n"
           << "  \"legacy_ptex_lod\": " << (args.legacy_ptex_lod ? "true" : "false") << ",\n"
           << "  \"hits\": " << hit_total << ",\n"
           << "  \"pos_matched\": " << matched_total << ",\n"
           << "  \"grazing_skipped\": " << grazing_mismatches << ",\n";
        write_json_b("vs_mipmatched_all", vs_mip_all, true);
        write_json_b("vs_mipmatched_interior", vs_mip_interior, true);
        write_json_b("vs_mipmatched_boundary", vs_mip_bound, true);
        write_json_b("vs_mipmatched_subtri0", vs_mip_sub0, true);
        write_json_b("vs_mipmatched_subtri1", vs_mip_sub1, true);
        write_json_b("vs_mipmatched_diag", vs_mip_diag, true);
        write_json_b("vs_ind_ptexfilter_all", vs_filt_all, true);
        write_json_b("vs_ind_ptexfilter_interior", vs_filt_interior, true);
        write_json_b("vs_ind_ptexfilter_boundary", vs_filt_bound, true);
        write_json_b("vs_ind_ptexfilter_diag", vs_filt_diag, true);
        write_json_b("vs_ptexfilter_all", vs_filt_all, true);
        write_json_b("vs_flat_fallback_all", vs_flat_all, false);
        jf << "}\n";
    }
    return true;
}

} // namespace psycles::apps::usd

#endif
