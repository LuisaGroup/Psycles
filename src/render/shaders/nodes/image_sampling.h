#pragma once

#include "../../../luisa/cycles_texture_sampling.h"
#include "../context/scene_image.h"

#include <psycles/compiler/cycles_svm_compiler.h>
#include <psycles/luisa/cycles_svm.h>

#include <cstdint>
#include <limits>

namespace psycles::luisa_backend::cycles_svm::detail {

// Cycles SVM stores util/types_image.h values in ImageManager handles, while
// the established Psycles native sampler helper accepts the surface-program
// canonical order (closest, linear, cubic) and (repeat, clip, extend, mirror).
// This is the single boundary permutation between those two contracts.
[[nodiscard]] constexpr std::uint32_t image_sampling_family(
    compiler::cycles_svm::ImageInterpolation interpolation) noexcept {
  return ::psycles::luisa_backend::detail::
      cycles_svm_image_sampling_family(interpolation);
}

[[nodiscard]] constexpr std::uint32_t image_sampling_extension(
    compiler::cycles_svm::ImageExtension extension) noexcept {
  return ::psycles::luisa_backend::detail::
      cycles_svm_image_sampling_extension(extension);
}

[[nodiscard]] constexpr bool image_sampling_adapter_contract_holds() noexcept {
  using compiler::cycles_svm::ImageExtension;
  using compiler::cycles_svm::ImageInterpolation;
  return image_sampling_family(ImageInterpolation::linear) == 1u &&
         image_sampling_family(ImageInterpolation::closest) == 0u &&
         image_sampling_family(ImageInterpolation::cubic) == 2u &&
         image_sampling_family(ImageInterpolation::smart) == 2u &&
         image_sampling_extension(ImageExtension::repeat) == 0u &&
         image_sampling_extension(ImageExtension::extend) == 2u &&
         image_sampling_extension(ImageExtension::clip) == 1u &&
         image_sampling_extension(ImageExtension::mirror) == 3u;
}

static_assert(image_sampling_adapter_contract_holds());

template<typename TextureHeap>
[[nodiscard]] luisa::compute::Float4 sample_image_2d(
    const TextureHeap &textures,
    luisa::compute::Expr<std::uint32_t> resource_handle,
    const Dual2 &uv,
    compiler::cycles_svm::ImageInterpolation interpolation,
    compiler::cycles_svm::ImageExtension extension) noexcept {
  auto sample_uv = uv.val;
  // Blender UVs are bottom-up; Psycles uploads decoded rows top-down. Cycles'
  // own device image layer performs the equivalent storage-orientation
  // adaptation below the SVM handler.
  sample_uv.y = 1.0f - sample_uv.y;
  return ::psycles::luisa_backend::detail::sample_cycles_texture_2d(
      textures, resource_handle, sample_uv,
      image_sampling_family(interpolation),
      image_sampling_extension(extension));
}

[[nodiscard]] inline luisa::compute::Float4
expand_cycles_svm_image_channels(
    luisa::compute::Float4 sample,
    luisa::compute::Expr<std::uint32_t> sampler_bits) noexcept {
  namespace scene_detail = ::psycles::luisa_backend::detail;
  const luisa::compute::UInt channel_mode =
      (sampler_bits & scene_detail::cycles_svm_image_channel_mode_mask) >>
      scene_detail::cycles_svm_image_channel_mode_shift;
  luisa::compute::Float4 expanded = sample;
  $if(channel_mode == scene_detail::cycles_svm_image_channel_mode_gray_opaque) {
    expanded = luisa::compute::make_float4(sample.x, sample.x, sample.x, 1.0f);
  }
  $elif(channel_mode == scene_detail::cycles_svm_image_channel_mode_gray_alpha) {
    expanded =
        luisa::compute::make_float4(sample.x, sample.x, sample.x, sample.y);
  };
  return expanded;
}

// Cycles kernel/device/gpu/image.h: the ImageManager handle selects a texture
// object with an immutable sampler. Only ordinary versus bicubic sampling
// changes the device algebra; filter/extension do not clone shader branches.
template<typename TextureHeap, typename ImageBindingBuffer>
[[nodiscard]] luisa::compute::Float4 sample_scene_image_2d(
    const TextureHeap &textures,
    const ImageBindingBuffer &bindings,
    luisa::compute::Expr<std::int32_t> image_id,
    const Dual2 &uv,
    bool has_bicubic = true,
    bool has_load_failed = true,
    bool contiguous_slots = false,
    std::uint32_t base_slot = 0u,
    std::uint32_t image_count = ~0u,
    bool has_compact_channel_images = false) noexcept {
  namespace scene_detail = ::psycles::luisa_backend::detail;

  // Original kernel/device/gpu/image.h: both an absent image handle and a
  // failed full-image load return before UV wrapping or any texture access.
  luisa::compute::Float4 result = luisa::compute::make_float4(1.0f, 0.0f, 1.0f, 1.0f);
  if (!has_bicubic && !has_load_failed && !has_compact_channel_images &&
      contiguous_slots) {
    if (image_count == 0u) {
      return result;
    }
    $if((image_id >= 0) & (image_id < static_cast<std::int32_t>(image_count))) {
      auto sample_uv = uv.val;
      sample_uv.y = 1.0f - sample_uv.y;
      const auto slot = base_slot + image_id.cast<std::uint32_t>();
      result = textures->tex2d(slot).sample(sample_uv);
    };
    return result;
  }
  $if(image_id != std::numeric_limits<std::int32_t>::max()) {
    const auto binding = bindings->read(image_id.cast<std::uint32_t>());
    const auto sample_valid = [&]() noexcept {
      auto texture = textures->tex2d(binding.texture_slot);
      auto sample_uv = uv.val;
      sample_uv.y = 1.0f - sample_uv.y;
      if (has_bicubic) {
        const luisa::compute::UInt interpolation =
            binding.sampler & scene_detail::cycles_svm_image_interpolation_mask;
        $if(interpolation == 2u) {
          result = scene_detail::sample_cycles_texture_2d_bicubic(
              texture, sample_uv,
              [&](luisa::compute::Float u, luisa::compute::Float v) noexcept {
                return texture.sample(luisa::compute::make_float2(u, v));
              });
        } $else {
          result = texture.sample(sample_uv);
        };
      } else {
        result = texture.sample(sample_uv);
      }
      if (has_compact_channel_images) {
        result = expand_cycles_svm_image_channels(result, binding.sampler);
      }
    };
    if (has_load_failed) {
      $if((binding.sampler & scene_detail::cycles_svm_image_load_failed_flag) == 0u) {
        sample_valid();
      };
    } else {
      sample_valid();
    }
  };
  return result;
}

template<typename TextureHeap, typename ImageBindingBuffer, typename MipDescBuffer>
[[nodiscard]] luisa::compute::Float4 sample_scene_image_2d_isotropic(
    const TextureHeap &textures,
    const ImageBindingBuffer &bindings,
    const MipDescBuffer &mip_descs,
    luisa::compute::Expr<std::int32_t> image_id,
    const Dual2 &uv,
    bool has_load_failed = true,
    bool has_compact_channel_images = false) noexcept {
  namespace scene_detail = ::psycles::luisa_backend::detail;
  luisa::compute::Float4 result = luisa::compute::make_float4(1.0f, 0.0f, 1.0f, 1.0f);
  $if((image_id >= 0) &
      (image_id != std::numeric_limits<std::int32_t>::max())) {
    const auto idx = image_id.cast<std::uint32_t>();
    const auto binding = bindings->read(idx);
    const auto sample_valid = [&]() noexcept {
      const auto mip_desc = mip_descs->read(idx);
      auto texture = textures->tex2d(binding.texture_slot);
      auto sample_uv = uv.val;
      sample_uv.y = 1.0f - sample_uv.y;
      const auto duv_dx = luisa::compute::make_float2(uv.dx.x, -uv.dx.y);
      const auto duv_dy = luisa::compute::make_float2(uv.dy.x, -uv.dy.y);
      const luisa::compute::UInt interpolation =
          binding.sampler & scene_detail::cycles_svm_image_interpolation_mask;
      result = scene_detail::sample_direct_texture_2d_isotropic(
          texture, sample_uv, duv_dx, duv_dy, mip_desc.x, mip_desc.y,
          mip_desc.z, interpolation);
      if (has_compact_channel_images) {
        result = expand_cycles_svm_image_channels(result, binding.sampler);
      }
    };
    if (has_load_failed) {
      $if((binding.sampler & scene_detail::cycles_svm_image_load_failed_flag) == 0u) {
        sample_valid();
      };
    } else {
      sample_valid();
    }
  };
  return result;
}

} // namespace psycles::luisa_backend::cycles_svm::detail
