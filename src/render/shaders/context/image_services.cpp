#include "../../world/geometry/indexed_quad_access.h"
#include <psycles/platform/native_vector_math.h>
#include "../nodes/gradient_cloud.h"
#include "../../world/geometry/packed_geometry_access.h"
#include "kernel_globals.h"
#include <psycles/platform/device_execution.h>

#include "../nodes/image_sampling.h"
#include "../../schedule/memory/vt/udim_lookup.h"
#include "evaluation.h"
#include "../../schedule/memory/vt/cache.h"

#include <psycles/render/shaders/nodes/noise.h>
#include <psycles/render/integrators/transport/ray_differential.h>
#include <psycles/platform/transform.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <utility>

#include <luisa/core/logging.h>
#include <luisa/dsl/struct.h>

namespace psycles::render::detail {
namespace {

using namespace luisa::compute;
namespace svm = ::psycles::render::shaders;
namespace svm_detail = ::psycles::render::shaders::detail;
namespace abi = ::psycles::compiler::svm;

} // namespace

std::optional<svm::DirectImageSlotInfo>
PathCyclesSvmKernelGlobals::direct_image_slot_info(
    std::int32_t image_texture_id) const noexcept {
  if (_vt_preflight_weight != nullptr || !_scene || !_scene->shader_runtime ||
      image_texture_id < 0 || _scene->shader_runtime->udim.needs_lookup(image_texture_id) ||
      static_cast<std::size_t>(image_texture_id) >=
          _scene->shader_runtime->image_bindings.size()) {
    return std::nullopt;
  }
  const auto &vt = _scene->virtual_texture_cache;
  const bool use_vt =
      vt && !_force_direct_textures && _vt_miss_page != nullptr &&
      !vt->eager_fallback_active();
  if (use_vt && vt->is_virtual_binding(image_texture_id)) {
    return std::nullopt;
  }
  const bool vt_isotropic =
      use_vt && luisa_texture_mip_mode_uses_mipmaps(vt->mip_mode());
  const bool direct_isotropic =
      luisa_texture_mip_mode_uses_mipmaps(_scene->direct_texture_mip_mode) ||
      vt_isotropic;
  if (direct_isotropic && _scene->direct_image_mip_descs) {
    return std::nullopt;
  }
  const auto &b = _scene->shader_runtime->image_bindings[static_cast<std::size_t>(
      image_texture_id)];
  if ((b.sampler & (cycles_svm_image_load_failed_flag |
                    cycles_svm_image_ptex_flag)) != 0u ||
      (b.sampler & cycles_svm_image_interpolation_mask) == 2u) {
    return std::nullopt;
  }
  const std::uint32_t ch_mode =
      (b.sampler & cycles_svm_image_channel_mode_mask) >>
      cycles_svm_image_channel_mode_shift;
  return svm::DirectImageSlotInfo{
      .texture_slot = b.texture_slot,
      .channel_mode = ch_mode};
}

Float4 PathCyclesSvmKernelGlobals::kernel_image_interp_direct_slot(
    svm::ShaderData &, Expr<std::uint32_t> texture_slot,
    std::uint32_t channel_mode, const svm::Dual2 &uv) const noexcept {
  const auto sample_uv = make_float2(uv.val.x, 1.0f - uv.val.y);
  const auto s = _scene->texture_heap->tex2d(texture_slot).sample(sample_uv);
  if (channel_mode == cycles_svm_image_channel_mode_gray_opaque) {
    return make_float4(s.x, s.x, s.x, 1.0f);
  }
  if (channel_mode == cycles_svm_image_channel_mode_gray_alpha) {
    return make_float4(s.x, s.x, s.x, s.y);
  }
  return s;
}

Float4 PathCyclesSvmKernelGlobals::kernel_image_interp_with_udim(
    svm::ShaderData &sd, Expr<std::int32_t> image_texture_id,
    const svm::Dual2 &uv) const noexcept {
  const auto &runtime = *_scene->shader_runtime;
  const auto cid = platform::try_const_int(image_texture_id);
  if (!runtime.udim_lookup || (cid && !runtime.udim.needs_lookup(*cid))) {
    return kernel_image_interp_resolved(sd, image_texture_id, uv);
  }
  Float2 local_uv = uv.val;
  UInt fallback_end = 0u;
  Bool first_row_at_v_zero = false;
  const auto binding = resolve_udim_binding(
      *runtime.udim_lookup, runtime.udim.logical_count, image_texture_id, local_uv,
      fallback_end, first_row_at_v_zero);
  // Never issue a demand, sample a neighboring tile, or touch an unbound
  // bindless resource when an authored UDIM has a hole.
  Float4 result = make_float4(1.0f, 0.0f, 1.0f, 1.0f);
  $if(binding != ~0u) {
    // The ordinary sampler addresses rows with 1-v. Compensate locally,
    // including the gradients used for anisotropic filtering.
    local_uv.y = select(local_uv.y, 1.0f - local_uv.y, first_row_at_v_zero);
    const auto scale = make_float2(1.f, select(1.f, -1.f, first_row_at_v_zero));
    result = kernel_image_interp_resolved(
        sd, binding.cast<std::int32_t>(),
        svm::Dual2{.val = local_uv, .dx = uv.dx * scale, .dy = uv.dy * scale});
  }
  $elif(fallback_end != 0u) {
    const auto a = (*runtime.udim_lookup)->read(fallback_end - 2u);
    const auto b = (*runtime.udim_lookup)->read(fallback_end - 1u);
    result = make_float4(a.as<luisa::float2>(), b.as<luisa::float2>());
  };
  return result;
}

void PathCyclesSvmKernelGlobals::project_surface_footprint(
    svm::ShaderData &sd) const noexcept {
  // Surface-projected ray differentials onto the hit tangent plane
  // (preserving primary perspective/orthographic pixel footprints and
  // secondary/DOF elliptical ray-cone projections) instead of compact
  // isotropic sphere-radius tangent derivatives.
  const Float3 D = platform::vector_math::normalize_with_length_floor(-sd.wi);
  const Float cos_theta = dot(D, sd.Ng);
  const Float safe_cos = select(
      select(-1.0f / 32.0f, 1.0f / 32.0f, cos_theta >= 0.0f),
      cos_theta,
      abs(cos_theta) >= (1.0f / 32.0f));

  const bool rectilinear_proj =
      (_camera_projection == CameraProjection::perspective) ||
      (_camera_projection == CameraProjection::orthographic);
  const Bool has_dof =
      (_parameters.camera_aperture_radius > 0.0f) &
      (_parameters.camera_focal_distance > 0.0f);
  const Bool can_pinhole_proj =
      rectilinear_proj
        ? (_is_primary_camera_ray & !has_dof & (_parameters.camera_film.x == 0.0f))
          : Bool(false);
  const Float3 P_cam = platform::transform::point(_world_to_camera, sd.P);
  const Float3 plane_cam = platform::transform::perspective(
      _parameters.camera_raster_to_camera, make_float3(0.0f, 0.0f, 0.0f));
  // `_world_to_camera` uses Blender -Z while `camera_raster_to_camera`
  // uses Cycles +Z (`near_clip`).
  const Float z_cycles = -P_cam.z;
  const Float persp_ratio = integrators::transport::differentials::perspective_footprint_scale(
      plane_cam.z, z_cycles);
  const Bool pinhole_valid =
      (_camera_projection == CameraProjection::perspective)
          ? (can_pinhole_proj & (persp_ratio > 0.0f))
          : can_pinhole_proj;
  const Float pinhole_scale =
      (_camera_projection == CameraProjection::perspective)
          ? max(persp_ratio, 0.0f)
          : Float(1.0f);
  const Float3 pinhole_dP_dx =
      pinhole_scale *
      (_parameters.camera_dx -
       (dot(_parameters.camera_dx, sd.Ng) / safe_cos) * D);
  const Float3 pinhole_dP_dy =
      pinhole_scale *
      (_parameters.camera_dy -
       (dot(_parameters.camera_dy, sd.Ng) / safe_cos) * D);

  const Float3 n_cross_d = cross(D, sd.Ng);
  const Float n_cross_d_len2 = dot(n_cross_d, n_cross_d);
  const Bool has_inc_plane = n_cross_d_len2 > 1.0e-12f;
  const Float3 ortho_ref = select(
      make_float3(1.0f, 0.0f, 0.0f),
      make_float3(0.0f, 1.0f, 0.0f),
      abs(D.x) > 0.9f);
  const Float3 fallback_b1 =
      platform::vector_math::normalize_with_length_floor(cross(ortho_ref, D));
  const Float3 inc_b1 =
      n_cross_d * rsqrt(max(n_cross_d_len2, 1.0e-12f));
  const Float3 b1 = select(fallback_b1, inc_b1, has_inc_plane);
  const Float3 b2 = cross(D, b1);
  const Float3 cone_dP_dx =
      sd.dP * (b1 - (dot(b1, sd.Ng) / safe_cos) * D);
  const Float3 cone_dP_dy =
      sd.dP * (b2 - (dot(b2, sd.Ng) / safe_cos) * D);

  const Float3 dP_dx = select(cone_dP_dx, pinhole_dP_dx, pinhole_valid);
  const Float3 dP_dy = select(cone_dP_dy, pinhole_dP_dy, pinhole_valid);

  const Float len_u = length(sd.dPdu);
  const Float len_v = length(sd.dPdv);
  const Float max_len = max(len_u, len_v);
  const Float inv_max_len = 1.0f / max(max_len, 1.0e-12f);
  const Float3 u_n = sd.dPdu * inv_max_len;
  const Float3 v_n = sd.dPdv * inv_max_len;
  const Float3 cross_n = cross(u_n, v_n);
  const Float area2_n = dot(cross_n, cross_n);
  const Bool is_tri =
      (sd.type & static_cast<std::uint32_t>(abi::PRIMITIVE_TRIANGLE)) != 0u;
  $if(is_tri & (max_len > 1.0e-12f) & (area2_n > 1.0e-12f)) {
    const Float inv_denom = inv_max_len / max(area2_n, 1.0e-12f);
    sd.du.dx = dot(cross(dP_dx, v_n), cross_n) * inv_denom;
    sd.du.dy = dot(cross(dP_dy, v_n), cross_n) * inv_denom;
    sd.dv.dx = dot(cross(u_n, dP_dx), cross_n) * inv_denom;
    sd.dv.dy = dot(cross(u_n, dP_dy), cross_n) * inv_denom;
  };
}

Float4 PathCyclesSvmKernelGlobals::kernel_image_interp_resolved(
    svm::ShaderData &sd, Expr<std::int32_t> image_texture_id,
    const svm::Dual2 &uv) const noexcept {
  const auto &vt = _scene->virtual_texture_cache;
  const auto &direct_ptex = _scene->direct_ptex_store;
  const bool use_vt =
      vt && !_force_direct_textures && _vt_miss_page != nullptr &&
      !vt->eager_fallback_active();
  const auto warn_null_vt_miss_page = [&](const char *branch) noexcept {
    if (vt && !_force_direct_textures && _vt_miss_page == nullptr &&
        _vt_preflight_weight == nullptr && !vt->eager_fallback_active()) {
      static std::atomic<bool> warned{false};
      if (!warned.exchange(true, std::memory_order_relaxed)) {
        LUISA_WARNING(
            "VirtualTextureCache lookup ({}) emitted with _vt_miss_page == "
            "nullptr and _vt_preflight_weight == nullptr; VT sampling is "
            "bypassed and may return the magenta sentinel.",
            branch);
      }
    }
  };
  struct PtexCoordSample {
    Bool valid;
    UInt face_id;
    svm::Dual2 uv;
  };
  const auto read_ptex_coords = [&]() noexcept -> PtexCoordSample {
    const auto face_desc = svm::find_attribute(
        *this, sd, static_cast<luisa::ulong>(abi::ATTR_STD_PTEX_FACE_ID));
    const auto uv_desc = svm::find_attribute(
        *this, sd, static_cast<luisa::ulong>(abi::ATTR_STD_PTEX_UV));
    const Float raw_face_f =
        svm::primitive_surface_attribute_float(*this, sd, face_desc);
    svm::ShaderData ptex_sd = sd;
    const bool use_projected_derivatives =
        !(_scene && _scene->ptex_legacy_compact_derivatives);
    if (use_projected_derivatives) {
      project_surface_footprint(ptex_sd);
    }
    const Bool has_uv = attribute_found(uv_desc);
    UInt face_id = 0u;
    svm::Dual2 ptex_uv{
        .val = make_float2(0.0f),
        .dx = make_float2(0.0f),
        .dy = make_float2(0.0f)};
    $if(has_uv) {
      face_id = cast<luisa::uint>(max(raw_face_f + 0.5f, 0.0f));
      ptex_uv =
          svm::primitive_surface_attribute_float2_derivative(*this, ptex_sd, uv_desc);
    }
    $else {
      const UInt bits = raw_face_f.as<luisa::uint>();
      face_id = (bits >> 10u) & 0x3ffffu;
      const Bool is_special = ((bits >> 28u) & 1u) != 0u;
      $if(is_special) {
        const UInt scode = bits & 3u;
        const auto eval_special = [&](Expr<float> du_v,
                                      Expr<float> dv_v) noexcept -> Float2 {
          const Float2 t0 = make_float2(du_v + 0.5f * dv_v, dv_v);
          const Float2 t1 = make_float2(0.5f * du_v + dv_v, du_v);
          return select(select(t0, t1, scode == 1u), make_float2(0.0f),
                        scode >= 2u);
        };
        ptex_uv.val = eval_special(ptex_sd.u, ptex_sd.v);
        ptex_uv.dx = eval_special(ptex_sd.du.dx, ptex_sd.dv.dx);
        ptex_uv.dy = eval_special(ptex_sd.du.dy, ptex_sd.dv.dy);
      }
      $else {
        const UInt code = bits & 3u;
        const UInt ix = (bits >> 2u) & 7u;
        const UInt iy = (bits >> 5u) & 7u;
        const UInt level = (bits >> 8u) & 3u;
        const Float scale = 1.0f / cast<float>(1u << level);
        const Bool is_sub1 = (code & 1u) != 0u;
        const Bool swap_uv = (code & 2u) != 0u;
        const auto eval_unit_quad = [&](Expr<float> du_val,
                                        Expr<float> dv_val) noexcept -> Float2 {
          const Float eu = select(du_val, dv_val, swap_uv);
          const Float ev = select(dv_val, du_val, swap_uv);
          const Float s = eu + ev;
          return select(make_float2(s, ev), make_float2(eu, s), is_sub1);
        };
        const Float2 origin = make_float2(cast<float>(ix), cast<float>(iy));
        ptex_uv.val = (origin + eval_unit_quad(ptex_sd.u, ptex_sd.v)) * scale;
        ptex_uv.dx = eval_unit_quad(ptex_sd.du.dx, ptex_sd.dv.dx) * scale;
        ptex_uv.dy = eval_unit_quad(ptex_sd.du.dy, ptex_sd.dv.dy) * scale;
      };
    };
    const Bool valid = attribute_found(face_desc);
    return PtexCoordSample{
        .valid = valid, .face_id = face_id, .uv = ptex_uv};
  };

  const auto record_lod = [&](const VtLodSampleInfo &info) noexcept {
    if (_vt_preflight_weight != nullptr) {
      return;
    }
    $if(info.valid) {
      sd.lod_sample_count += 1u;
      sd.lod_continuous_sum += info.continuous_lod;
      sd.lod_requested_sum += info.requested_mip;
      sd.lod_sampled_sum += info.sampled_mip;
      sd.lod_aniso_sum += info.aniso_ratio;
      sd.lod_tap_sum += info.tap_count;
      const Float abs_diff = abs(info.requested_mip - info.sampled_mip);
      sd.lod_abs_diff_max = max(sd.lod_abs_diff_max, abs_diff);
      $if(abs_diff > 1.0e-4f) {
        sd.lod_mismatch_count += 1u;
      };
    };
  };

  if (const auto cid = platform::try_const_int(image_texture_id)) {
    constexpr auto magenta = luisa::make_float4(1.0f, 0.0f, 1.0f, 1.0f);
    if (*cid < 0 ||
        static_cast<std::size_t>(*cid) >=
            _scene->shader_runtime->image_bindings.size()) {
      return make_float4(magenta);
    }
    const auto &b =
        _scene->shader_runtime->image_bindings[static_cast<std::size_t>(*cid)];
    if ((b.sampler & cycles_svm_image_load_failed_flag) != 0u) {
      return make_float4(magenta);
    }
    if ((b.sampler & cycles_svm_image_ptex_flag) != 0u) {
      if (_vt_preflight_weight != nullptr) {
        if (vt && !_force_direct_textures && !vt->eager_fallback_active() &&
            vt->has_ptex_images()) {
          const auto [valid_ptex, face_id, ptex_uv] = read_ptex_coords();
          $if(valid_ptex) {
            vt->record_preflight_demand_ptex(
                image_texture_id, face_id, ptex_uv.val, ptex_uv.dx, ptex_uv.dy,
                *_vt_preflight_weight);
          };
        }
        return make_float4(0.5f, 0.5f, 0.5f, 0.5f);
      }
      if (vt && vt->has_ptex_images()) {
        warn_null_vt_miss_page("const ptex");
      }
      if (use_vt && vt->has_ptex_images()) {
        const auto [valid_ptex, face_id, ptex_uv] = read_ptex_coords();
        Float4 out = make_float4(magenta);
        $if(valid_ptex) {
          VtLodSampleInfo lod_info;
          out = vt->sample_ptex_const(
              *cid, face_id, ptex_uv.val, ptex_uv.dx, ptex_uv.dy,
              _vt_miss_page, false, &lod_info);
          record_lod(lod_info);
        };
        return out;
      }
      if (direct_ptex && direct_ptex->has_ptex_images()) {
        const auto [valid_ptex, face_id, ptex_uv] = read_ptex_coords();
        Float4 out = make_float4(magenta);
        $if(valid_ptex) {
          VtLodSampleInfo lod_info;
          out = direct_ptex->sample_ptex_const(
              *cid, face_id, ptex_uv.val, ptex_uv.dx, ptex_uv.dy, &lod_info);
          record_lod(lod_info);
        };
        return out;
      }
      return make_float4(magenta);
    }
  }

  auto sample_uv = uv.val;
  sample_uv.y = 1.0f - sample_uv.y;
  const auto duv_dx = make_float2(uv.dx.x, -uv.dx.y);
  const auto duv_dy = make_float2(uv.dy.x, -uv.dy.y);
  if (_vt_preflight_weight != nullptr) {
    if (vt && !_force_direct_textures && !vt->eager_fallback_active()) {
      const bool has_dyn_ptex =
          vt->has_ptex_images() && _scene->shader_runtime->image_binding_buffer.has_value();
      if (has_dyn_ptex) {
        const auto count_u =
            static_cast<luisa::uint>(_scene->shader_runtime->image_bindings.size());
        const auto valid_id =
            (image_texture_id >= 0) & (cast<luisa::uint>(image_texture_id) < count_u);
        $if(valid_id) {
          const auto b = (*_scene->shader_runtime->image_binding_buffer)->read(
              cast<luisa::uint>(image_texture_id));
          $if((b.sampler & cycles_svm_image_ptex_flag) != 0u) {
            const auto [valid_ptex, face_id, ptex_uv] = read_ptex_coords();
            $if(valid_ptex) {
              vt->record_preflight_demand_ptex(
                  image_texture_id, face_id, ptex_uv.val, ptex_uv.dx,
                  ptex_uv.dy, *_vt_preflight_weight);
            };
          } $else {
            if (luisa_texture_mip_mode_uses_mipmaps(vt->mip_mode())) {
              vt->record_preflight_demand_2d(
                  image_texture_id, sample_uv, duv_dx, duv_dy,
                  *_vt_preflight_weight);
            } else {
              vt->record_preflight_demand_2d(
                  image_texture_id, sample_uv, *_vt_preflight_weight);
            }
          };
        };
      } else {
        if (luisa_texture_mip_mode_uses_mipmaps(vt->mip_mode())) {
          vt->record_preflight_demand_2d(
              image_texture_id, sample_uv, duv_dx, duv_dy,
              *_vt_preflight_weight);
        } else {
          vt->record_preflight_demand_2d(
              image_texture_id, sample_uv, *_vt_preflight_weight);
        }
      }
    }
    return make_float4(0.5f, 0.5f, 0.5f, 0.5f);
  }
  const bool vt_isotropic =
      use_vt && luisa_texture_mip_mode_uses_mipmaps(vt->mip_mode());
  const bool direct_isotropic =
      luisa_texture_mip_mode_uses_mipmaps(_scene->direct_texture_mip_mode) ||
      vt_isotropic;

  if (const auto cid = platform::try_const_int(image_texture_id)) {
    constexpr auto magenta = luisa::make_float4(1.0f, 0.0f, 1.0f, 1.0f);
    if (*cid < 0 ||
        static_cast<std::size_t>(*cid) >=
            _scene->shader_runtime->image_bindings.size()) {
      return make_float4(magenta);
    }
    const auto &b =
        _scene->shader_runtime->image_bindings[static_cast<std::size_t>(*cid)];
    if ((b.sampler & cycles_svm_image_load_failed_flag) != 0u) {
      return make_float4(magenta);
    }
    if (vt && vt->is_virtual_binding(*cid)) {
      warn_null_vt_miss_page("const 2d virtual");
    }
    if (use_vt && vt->is_virtual_binding(*cid)) {
      VtLodSampleInfo lod_info;
      Float4 out = vt_isotropic
                       ? vt->sample_2d_const_mip(
                             *cid, sample_uv, duv_dx, duv_dy, _vt_miss_page,
                             false, &lod_info)
                       : vt->sample_2d_const(*cid, sample_uv, _vt_miss_page,
                                             false, &lod_info);
      record_lod(lod_info);
      return out;
    }
    auto texture = _scene->texture_heap->tex2d(b.texture_slot);
    const std::uint32_t ch_mode =
        (b.sampler & cycles_svm_image_channel_mode_mask) >>
        cycles_svm_image_channel_mode_shift;
    const auto expand_channels = [&](Float4 s) noexcept -> Float4 {
      if (ch_mode == cycles_svm_image_channel_mode_gray_opaque) {
        return make_float4(s.x, s.x, s.x, 1.0f);
      }
      if (ch_mode == cycles_svm_image_channel_mode_gray_alpha) {
        return make_float4(s.x, s.x, s.x, s.y);
      }
      return s;
    };
    if (direct_isotropic && _scene->direct_image_mip_descs) {
      const auto mip_desc = _scene->direct_image_mip_descs->read(
          static_cast<luisa::uint>(*cid));
      return expand_channels(sample_direct_texture_2d_isotropic(
          texture, sample_uv, duv_dx, duv_dy, mip_desc.x, mip_desc.y,
          mip_desc.z, UInt(b.sampler & cycles_svm_image_interpolation_mask)));
    }
    if ((b.sampler & cycles_svm_image_interpolation_mask) == 2u) {
      return expand_channels(sample_cycles_texture_2d_bicubic(
          texture, sample_uv, [&](Float u, Float v) noexcept {
            return texture.sample(make_float2(u, v));
          }));
    }
    return expand_channels(texture.sample(sample_uv));
  }
  if (vt && ((vt->has_ptex_images() &&
              _scene->shader_runtime->image_binding_buffer.has_value()) ||
             vt->has_virtual_images())) {
    warn_null_vt_miss_page("dynamic ptex/2d");
  }
  const bool has_any_ptex =
      ((use_vt && vt->has_ptex_images()) ||
       (direct_ptex && direct_ptex->has_ptex_images())) &&
      _scene->shader_runtime->image_binding_buffer.has_value();
  if (has_any_ptex) {
    Float4 out_col = make_float4(1.0f, 0.0f, 1.0f, 1.0f);
    const auto count_u =
        static_cast<luisa::uint>(_scene->shader_runtime->image_bindings.size());
    $if((image_texture_id >= 0) & (cast<luisa::uint>(image_texture_id) < count_u)) {
      const auto b = (*_scene->shader_runtime->image_binding_buffer)->read(
          cast<luisa::uint>(image_texture_id));
      $if((b.sampler & cycles_svm_image_ptex_flag) != 0u) {
        const auto [valid_ptex, face_id, ptex_uv] = read_ptex_coords();
        $if(valid_ptex) {
          if (use_vt && vt->has_ptex_images()) {
            VtLodSampleInfo lod_info;
            out_col = vt->sample_ptex_dynamic(
                image_texture_id, face_id, ptex_uv.val, ptex_uv.dx,
                ptex_uv.dy, _vt_miss_page, false, &lod_info);
            record_lod(lod_info);
          } else if (direct_ptex && direct_ptex->has_ptex_images()) {
            VtLodSampleInfo lod_info;
            out_col = direct_ptex->sample_ptex_dynamic(
                image_texture_id, face_id, ptex_uv.val, ptex_uv.dx,
                ptex_uv.dy, &lod_info);
            record_lod(lod_info);
          }
        };
      } $else {
        if (use_vt && vt->has_virtual_images()) {
          VtLodSampleInfo lod_info;
          out_col = vt_isotropic
                        ? vt->sample_2d_dynamic_mip(
                              image_texture_id, sample_uv, duv_dx, duv_dy,
                              _scene->texture_heap, _vt_miss_page, false,
                              &lod_info)
                        : vt->sample_2d_dynamic(
                              image_texture_id, sample_uv, _scene->texture_heap,
                              _vt_miss_page, false, &lod_info);
          record_lod(lod_info);
        } else if (direct_isotropic && _scene->direct_image_mip_descs) {
          out_col = svm_detail::sample_scene_image_2d_isotropic(
              _scene->texture_heap,
              *_scene->shader_runtime->image_binding_buffer,
              _scene->direct_image_mip_descs,
              image_texture_id, uv,
              _has_failed_images, _has_compact_channel_images);
        } else {
          out_col = svm_detail::sample_scene_image_2d(
              _scene->texture_heap,
              *_scene->shader_runtime->image_binding_buffer,
              image_texture_id, uv,
              _has_bicubic_images, _has_failed_images,
              _contiguous_texture_slots, _base_texture_slot,
              _image_binding_count, _has_compact_channel_images);
        }
      };
    };
    return out_col;
  }
  if (use_vt && vt->has_virtual_images()) {
    VtLodSampleInfo lod_info;
    Float4 out = vt_isotropic
                     ? vt->sample_2d_dynamic_mip(
                           image_texture_id, sample_uv, duv_dx, duv_dy,
                           _scene->texture_heap, _vt_miss_page, false,
                           &lod_info)
                     : vt->sample_2d_dynamic(
                           image_texture_id, sample_uv, _scene->texture_heap,
                           _vt_miss_page, false, &lod_info);
    record_lod(lod_info);
    return out;
  }
  if (!_scene->shader_runtime->image_binding_buffer) {
    dsl::unreachable(
        "image SVM node reached without a Cycles image binding table");
    return make_float4(0.0f);
  }
  if (direct_isotropic && _scene->direct_image_mip_descs) {
    return svm_detail::sample_scene_image_2d_isotropic(
        _scene->texture_heap,
        *_scene->shader_runtime->image_binding_buffer,
        _scene->direct_image_mip_descs,
        image_texture_id, uv,
        _has_failed_images, _has_compact_channel_images);
  }
  return svm_detail::sample_scene_image_2d(
      _scene->texture_heap,
      *_scene->shader_runtime->image_binding_buffer,
      image_texture_id, uv,
      _has_bicubic_images, _has_failed_images,
      _contiguous_texture_slots, _base_texture_slot,
      _image_binding_count, _has_compact_channel_images);
}

Float4 PathCyclesSvmKernelGlobals::kernel_image_interp_3d(
    svm::ShaderData &, Expr<std::int32_t> id, Expr<luisa::float3> P,
    Expr<std::int32_t>, Expr<bool>) const noexcept {
  if (!_scene || !_scene->shader_runtime || !_scene->shader_runtime->geometry ||
      _scene->shader_runtime->geometry->image.volume_grids.empty()) {
    return make_float4(0.0f);
  }
  const auto &grid_buf = _scene->shader_runtime->geometry->volume_grid_buffer;
  const auto &voxel_buf = _scene->shader_runtime->geometry->volume_voxel_buffer;
  const UInt grid_count = static_cast<std::uint32_t>(
      _scene->shader_runtime->geometry->image.volume_grids.size());

  Float out_val = 0.0f;
  $if((id >= 0) & (id.cast<std::uint32_t>() < grid_count)) {
    const auto g = grid_buf.read(id.cast<std::uint32_t>());
    const Float3 uvw =
        (P - g.bounds_min_pad.xyz()) * g.bounds_inv_extent_pad.xyz();
    const Bool inside = all(uvw >= 0.0f) & all(uvw <= 1.0f);
    Bool dense = inside;
    const auto &fields = _scene->shader_runtime->geometry->image.volume_grids;
    if (std::any_of(fields.begin(), fields.end(), [](const auto &v) { return v.dim_x == 0u; })) {
      $if(g.dim_x == 0u) {
        dense = false;
        if (_volume_range_endpoint) {
          // Bound the complete field over each cell, even where a finite
          // set of trial positions would miss a narrow density peak.
          out_val = *_volume_range_endpoint;
        } else {
          $if(inside) {
            out_val = sample_cloud(voxel_buf, g.data_offset, P);
          };
        }
      };
    }
    $if(dense) {
      const Float3 dims_f = make_float3(
          g.dim_x.cast<float>(), g.dim_y.cast<float>(), g.dim_z.cast<float>());
      const Float3 fc = clamp(uvw * dims_f - 0.5f,
                              make_float3(0.0f),
                              max(dims_f - 1.0f, make_float3(0.0f)));
      const UInt3 i0 = make_uint3(
          fc.x.cast<std::uint32_t>(),
          fc.y.cast<std::uint32_t>(),
          fc.z.cast<std::uint32_t>());
      const UInt3 max_idx = make_uint3(
          max(g.dim_x, 1u) - 1u,
          max(g.dim_y, 1u) - 1u,
          max(g.dim_z, 1u) - 1u);
      const UInt3 i1 = min(i0 + 1u, max_idx);
      const Float3 f = fc - make_float3(
          i0.x.cast<float>(), i0.y.cast<float>(), i0.z.cast<float>());

      const auto sample_voxel = [&](Expr<std::uint32_t> vx,
                                    Expr<std::uint32_t> vy,
                                    Expr<std::uint32_t> vz) noexcept {
        const UInt idx = g.data_offset + (vz * g.dim_y + vy) * g.dim_x + vx;
        return voxel_buf.read(idx);
      };

      const Float c000 = sample_voxel(i0.x, i0.y, i0.z);
      const Float c100 = sample_voxel(i1.x, i0.y, i0.z);
      const Float c010 = sample_voxel(i0.x, i1.y, i0.z);
      const Float c110 = sample_voxel(i1.x, i1.y, i0.z);
      const Float c001 = sample_voxel(i0.x, i0.y, i1.z);
      const Float c101 = sample_voxel(i1.x, i0.y, i1.z);
      const Float c011 = sample_voxel(i0.x, i1.y, i1.z);
      const Float c111 = sample_voxel(i1.x, i1.y, i1.z);

      const Float c00 = lerp(c000, c100, f.x);
      const Float c10 = lerp(c010, c110, f.x);
      const Float c01 = lerp(c001, c101, f.x);
      const Float c11 = lerp(c011, c111, f.x);
      const Float c0 = lerp(c00, c10, f.y);
      const Float c1 = lerp(c01, c11, f.y);
      out_val = max(lerp(c0, c1, f.z), 0.0f);
    };
  };
  return make_float4(out_val, out_val, out_val, 1.0f);
}

} // namespace psycles::render::detail
