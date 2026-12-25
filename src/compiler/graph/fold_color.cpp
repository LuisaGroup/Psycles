/* SPDX-FileCopyrightText: 2011-2022 Blender Foundation
 *
 * SPDX-License-Identifier: Apache-2.0 */

#include "fold_color.h"
#include "fold_math.h"

#include <cmath>

namespace psycles::compiler::svm::fold {

[[nodiscard]] Vec3f apply_gamma(Vec3f color, float gamma) noexcept {
  if (gamma == 0.0f) {
    return {1.0f, 1.0f, 1.0f};
  }
  if (color.x > 0.0f) {
    color.x = std::pow(color.x, gamma);
  }
  if (color.y > 0.0f) {
    color.y = std::pow(color.y, gamma);
  }
  if (color.z > 0.0f) {
    color.z = std::pow(color.z, gamma);
  }
  return color;
}

[[nodiscard]] Vec3f brightness_contrast(Vec3f color, float brightness,
                                        float contrast) noexcept {
  const auto a = 1.0f + contrast;
  const auto b = brightness - contrast * 0.5f;
  color.x = maximum(a * color.x + b, 0.0f);
  color.y = maximum(a * color.y + b, 0.0f);
  color.z = maximum(a * color.z + b, 0.0f);
  return color;
}

[[nodiscard]] Vec3f invert_color(Vec3f color, float factor) noexcept {
  const Vec3f inverse{1.0f - color.x, 1.0f - color.y, 1.0f - color.z};
  return {color.x + factor * (inverse.x - color.x),
          color.y + factor * (inverse.y - color.y),
          color.z + factor * (inverse.z - color.z)};
}

namespace {

[[nodiscard]] Vec3f rgb_to_hsv(Vec3f rgb) noexcept {
  const auto cmax = std::fmax(rgb.x, std::fmax(rgb.y, rgb.z));
  const auto cmin = minimum(rgb.x, minimum(rgb.y, rgb.z));
  const auto cdelta = cmax - cmin;
  auto h = 0.0f;
  auto s = 0.0f;
  const auto v = cmax;

  if (cmax != 0.0f) {
    s = cdelta / cmax;
  }
  if (s != 0.0f) {
    const Vec3f c{(cmax - rgb.x) / cdelta, (cmax - rgb.y) / cdelta,
                  (cmax - rgb.z) / cdelta};
    if (rgb.x == cmax) {
      h = c.z - c.y;
    } else if (rgb.y == cmax) {
      h = 2.0f + c.x - c.z;
    } else {
      h = 4.0f + c.y - c.x;
    }
    h /= 6.0f;
    if (h < 0.0f) {
      h += 1.0f;
    }
  }
  return {h, s, v};
}

[[nodiscard]] Vec3f hsv_to_rgb(Vec3f hsv) noexcept {
  auto h = hsv.x;
  const auto s = hsv.y;
  const auto v = hsv.z;
  if (s == 0.0f) {
    return {v, v, v};
  }
  if (h == 1.0f) {
    h = 0.0f;
  }
  h *= 6.0f;
  const auto i = std::floor(h);
  const auto f = h - i;
  const auto p = v * (1.0f - s);
  const auto q = v * (1.0f - s * f);
  const auto t = v * (1.0f - s * (1.0f - f));
  if (i == 0.0f) {
    return {v, t, p};
  }
  if (i == 1.0f) {
    return {q, v, p};
  }
  if (i == 2.0f) {
    return {p, v, t};
  }
  if (i == 3.0f) {
    return {p, q, v};
  }
  if (i == 4.0f) {
    return {t, p, v};
  }
  return {v, p, q};
}

[[nodiscard]] Vec3f rgb_to_hsl(Vec3f rgb) noexcept {
  const auto cmax = std::fmax(rgb.x, std::fmax(rgb.y, rgb.z));
  const auto cmin = minimum(rgb.x, minimum(rgb.y, rgb.z));
  auto h = 0.0f;
  auto s = 0.0f;
  const auto l = minimum(1.0f, (cmax + cmin) / 2.0f);
  if (cmax != cmin) {
    const auto cdelta = cmax - cmin;
    s = l > 0.5f ? cdelta / (2.0f - cmax - cmin) : cdelta / (cmax + cmin);
    if (cmax == rgb.x) {
      h = (rgb.y - rgb.z) / cdelta + (rgb.y < rgb.z ? 6.0f : 0.0f);
    } else if (cmax == rgb.y) {
      h = (rgb.z - rgb.x) / cdelta + 2.0f;
    } else {
      h = (rgb.x - rgb.y) / cdelta + 4.0f;
    }
  }
  h /= 6.0f;
  return {h, s, l};
}

[[nodiscard]] Vec3f hsl_to_rgb(Vec3f hsl) noexcept {
  auto nr = std::fabs(hsl.x * 6.0f - 3.0f) - 1.0f;
  auto ng = 2.0f - std::fabs(hsl.x * 6.0f - 2.0f);
  auto nb = 2.0f - std::fabs(hsl.x * 6.0f - 4.0f);
  nr = clamp(nr, 0.0f, 1.0f);
  nb = clamp(nb, 0.0f, 1.0f);
  ng = clamp(ng, 0.0f, 1.0f);
  const auto chroma = (1.0f - std::fabs(2.0f * hsl.z - 1.0f)) * hsl.y;
  return {(nr - 0.5f) * chroma + hsl.z, (ng - 0.5f) * chroma + hsl.z,
          (nb - 0.5f) * chroma + hsl.z};
}

} // namespace

[[nodiscard]] Vec3f combine_color(NodeCombSepColorType type, Vec3f color) noexcept {
  switch (type) {
  case NODE_COMBSEP_COLOR_HSV:
    return hsv_to_rgb(color);
  case NODE_COMBSEP_COLOR_HSL:
    return hsl_to_rgb(color);
  case NODE_COMBSEP_COLOR_RGB:
  default:
    return color;
  }
}

[[nodiscard]] Vec3f separate_color(NodeCombSepColorType type, Vec3f color) noexcept {
  switch (type) {
  case NODE_COMBSEP_COLOR_HSV:
    return rgb_to_hsv(color);
  case NODE_COMBSEP_COLOR_HSL:
    return rgb_to_hsl(color);
  case NODE_COMBSEP_COLOR_RGB:
  default:
    return color;
  }
}

namespace {

[[nodiscard]] Vec3f interpolate(Vec3f a, Vec3f b, float t) noexcept {
  return {a.x + t * (b.x - a.x), a.y + t * (b.y - a.y),
          a.z + t * (b.z - a.z)};
}

[[nodiscard]] Vec3f mix_blend(float t, Vec3f color1, Vec3f color2) noexcept {
  return interpolate(color1, color2, t);
}

[[nodiscard]] Vec3f mix_add(float t, Vec3f color1, Vec3f color2) noexcept {
  return interpolate(color1,
                       {color1.x + color2.x, color1.y + color2.y,
                        color1.z + color2.z},
                       t);
}

[[nodiscard]] Vec3f mix_multiply(float t, Vec3f color1, Vec3f color2) noexcept {
  return interpolate(color1,
                       {color1.x * color2.x, color1.y * color2.y,
                        color1.z * color2.z},
                       t);
}

[[nodiscard]] Vec3f mix_screen(float t, Vec3f color1, Vec3f color2) noexcept {
  const auto tm = 1.0f - t;
  return {1.0f - (tm + t * (1.0f - color2.x)) * (1.0f - color1.x),
          1.0f - (tm + t * (1.0f - color2.y)) * (1.0f - color1.y),
          1.0f - (tm + t * (1.0f - color2.z)) * (1.0f - color1.z)};
}

[[nodiscard]] Vec3f mix_overlay(float t, Vec3f color1, Vec3f color2) noexcept {
  const auto tm = 1.0f - t;
  auto result = color1;
  if (result.x < 0.5f) {
    result.x *= tm + 2.0f * t * color2.x;
  } else {
    result.x =
        1.0f - (tm + 2.0f * t * (1.0f - color2.x)) * (1.0f - result.x);
  }
  if (result.y < 0.5f) {
    result.y *= tm + 2.0f * t * color2.y;
  } else {
    result.y =
        1.0f - (tm + 2.0f * t * (1.0f - color2.y)) * (1.0f - result.y);
  }
  if (result.z < 0.5f) {
    result.z *= tm + 2.0f * t * color2.z;
  } else {
    result.z =
        1.0f - (tm + 2.0f * t * (1.0f - color2.z)) * (1.0f - result.z);
  }
  return result;
}

[[nodiscard]] Vec3f mix_subtract(float t, Vec3f color1, Vec3f color2) noexcept {
  return interpolate(color1,
                       {color1.x - color2.x, color1.y - color2.y,
                        color1.z - color2.z},
                       t);
}

[[nodiscard]] Vec3f mix_divide(float t, Vec3f color1, Vec3f color2) noexcept {
  const auto tm = 1.0f - t;
  auto result = color1;
  if (color2.x != 0.0f) {
    result.x = tm * result.x + t * result.x / color2.x;
  }
  if (color2.y != 0.0f) {
    result.y = tm * result.y + t * result.y / color2.y;
  }
  if (color2.z != 0.0f) {
    result.z = tm * result.z + t * result.z / color2.z;
  }
  return result;
}

[[nodiscard]] Vec3f mix_difference(float t, Vec3f color1, Vec3f color2) noexcept {
  return interpolate(color1,
                       {std::fabs(color1.x - color2.x),
                        std::fabs(color1.y - color2.y),
                        std::fabs(color1.z - color2.z)},
                       t);
}

[[nodiscard]] Vec3f mix_exclusion(float t, Vec3f color1, Vec3f color2) noexcept {
  const auto result = interpolate(
      color1,
      {color1.x + color2.x - 2.0f * color1.x * color2.x,
       color1.y + color2.y - 2.0f * color1.y * color2.y,
       color1.z + color2.z - 2.0f * color1.z * color2.z},
      t);
  return {maximum(result.x, 0.0f), maximum(result.y, 0.0f),
          maximum(result.z, 0.0f)};
}

[[nodiscard]] Vec3f mix_darken(float t, Vec3f color1, Vec3f color2) noexcept {
  return interpolate(color1,
                       {minimum(color1.x, color2.x),
                        minimum(color1.y, color2.y),
                        minimum(color1.z, color2.z)},
                       t);
}

[[nodiscard]] Vec3f mix_lighten(float t, Vec3f color1, Vec3f color2) noexcept {
  return interpolate(color1,
                       {maximum(color1.x, color2.x),
                        maximum(color1.y, color2.y),
                        maximum(color1.z, color2.z)},
                       t);
}

[[nodiscard]] float mix_dodge_component(float t, float color1, float color2) noexcept {
  if (color1 != 0.0f) {
    auto value = 1.0f - t * color2;
    if (value <= 0.0f) {
      return 1.0f;
    }
    value = color1 / value;
    return value > 1.0f ? 1.0f : value;
  }
  return color1;
}

[[nodiscard]] Vec3f mix_dodge(float t, Vec3f color1, Vec3f color2) noexcept {
  return {mix_dodge_component(t, color1.x, color2.x),
          mix_dodge_component(t, color1.y, color2.y),
          mix_dodge_component(t, color1.z, color2.z)};
}

[[nodiscard]] float mix_burn_component(float t, float color1, float color2) noexcept {
  auto value = 1.0f - t + t * color2;
  if (value <= 0.0f) {
    return 0.0f;
  }
  value = 1.0f - (1.0f - color1) / value;
  if (value < 0.0f) {
    return 0.0f;
  }
  if (value > 1.0f) {
    return 1.0f;
  }
  return value;
}

[[nodiscard]] Vec3f mix_burn(float t, Vec3f color1, Vec3f color2) noexcept {
  return {mix_burn_component(t, color1.x, color2.x),
          mix_burn_component(t, color1.y, color2.y),
          mix_burn_component(t, color1.z, color2.z)};
}

[[nodiscard]] Vec3f mix_hue(float t, Vec3f color1, Vec3f color2) noexcept {
  auto result = color1;
  const auto hsv2 = rgb_to_hsv(color2);
  if (hsv2.y != 0.0f) {
    auto hsv = rgb_to_hsv(result);
    hsv.x = hsv2.x;
    result = interpolate(result, hsv_to_rgb(hsv), t);
  }
  return result;
}

[[nodiscard]] Vec3f mix_saturation(float t, Vec3f color1, Vec3f color2) noexcept {
  const auto tm = 1.0f - t;
  auto result = color1;
  auto hsv = rgb_to_hsv(result);
  if (hsv.y != 0.0f) {
    const auto hsv2 = rgb_to_hsv(color2);
    hsv.y = tm * hsv.y + t * hsv2.y;
    result = hsv_to_rgb(hsv);
  }
  return result;
}

[[nodiscard]] Vec3f mix_value(float t, Vec3f color1, Vec3f color2) noexcept {
  const auto tm = 1.0f - t;
  auto hsv = rgb_to_hsv(color1);
  const auto hsv2 = rgb_to_hsv(color2);
  hsv.z = tm * hsv.z + t * hsv2.z;
  return hsv_to_rgb(hsv);
}

[[nodiscard]] Vec3f mix_color(float t, Vec3f color1, Vec3f color2) noexcept {
  auto result = color1;
  const auto hsv2 = rgb_to_hsv(color2);
  if (hsv2.y != 0.0f) {
    auto hsv = rgb_to_hsv(result);
    hsv.x = hsv2.x;
    hsv.y = hsv2.y;
    result = interpolate(result, hsv_to_rgb(hsv), t);
  }
  return result;
}

[[nodiscard]] Vec3f mix_soft_light(float t, Vec3f color1, Vec3f color2) noexcept {
  const auto tm = 1.0f - t;
  const Vec3f screen{
      1.0f - (1.0f - color2.x) * (1.0f - color1.x),
      1.0f - (1.0f - color2.y) * (1.0f - color1.y),
      1.0f - (1.0f - color2.z) * (1.0f - color1.z)};
  return {
      tm * color1.x +
          t * ((1.0f - color1.x) * color2.x * color1.x +
               color1.x * screen.x),
      tm * color1.y +
          t * ((1.0f - color1.y) * color2.y * color1.y +
               color1.y * screen.y),
      tm * color1.z +
          t * ((1.0f - color1.z) * color2.z * color1.z +
               color1.z * screen.z)};
}

[[nodiscard]] Vec3f mix_linear_light(float t, Vec3f color1, Vec3f color2) noexcept {
  return {color1.x + t * (2.0f * color2.x - 1.0f),
          color1.y + t * (2.0f * color2.y - 1.0f),
          color1.z + t * (2.0f * color2.z - 1.0f)};
}

} // namespace

[[nodiscard]] Vec3f saturate(Vec3f color) noexcept {
  return {clamp(color.x, 0.0f, 1.0f),
          clamp(color.y, 0.0f, 1.0f),
          clamp(color.z, 0.0f, 1.0f)};
}

[[nodiscard]] Vec3f color_mix(NodeMix type, float t, Vec3f color1,
                              Vec3f color2) noexcept {
  switch (type) {
  case NODE_MIX_BLEND:
    return mix_blend(t, color1, color2);
  case NODE_MIX_ADD:
    return mix_add(t, color1, color2);
  case NODE_MIX_MUL:
    return mix_multiply(t, color1, color2);
  case NODE_MIX_SCREEN:
    return mix_screen(t, color1, color2);
  case NODE_MIX_OVERLAY:
    return mix_overlay(t, color1, color2);
  case NODE_MIX_SUB:
    return mix_subtract(t, color1, color2);
  case NODE_MIX_DIV:
    return mix_divide(t, color1, color2);
  case NODE_MIX_DIFF:
    return mix_difference(t, color1, color2);
  case NODE_MIX_EXCLUSION:
    return mix_exclusion(t, color1, color2);
  case NODE_MIX_DARK:
    return mix_darken(t, color1, color2);
  case NODE_MIX_LIGHT:
    return mix_lighten(t, color1, color2);
  case NODE_MIX_DODGE:
    return mix_dodge(t, color1, color2);
  case NODE_MIX_BURN:
    return mix_burn(t, color1, color2);
  case NODE_MIX_HUE:
    return mix_hue(t, color1, color2);
  case NODE_MIX_SAT:
    return mix_saturation(t, color1, color2);
  case NODE_MIX_VAL:
    return mix_value(t, color1, color2);
  case NODE_MIX_COL:
    return mix_color(t, color1, color2);
  case NODE_MIX_SOFT:
    return mix_soft_light(t, color1, color2);
  case NODE_MIX_LINEAR:
    return mix_linear_light(t, color1, color2);
  case NODE_MIX_CLAMP:
    return saturate(color1);
  }
  return {};
}

[[nodiscard]] Vec3f color_mix_clamped_factor(NodeMix type, float t, Vec3f color1,
                                             Vec3f color2) noexcept {
  return color_mix(type, clamp(t, 0.0f, 1.0f), color1, color2);
}

} // namespace psycles::compiler::svm::fold
