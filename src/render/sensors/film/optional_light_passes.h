#pragma once

#include <luisa/dsl/sugar.h>
#include <psycles/scene/render.h>
#include <psycles/render/volumes/volume_guiding.h>

#include <algorithm>
#include <cstddef>
#include <cstdlib>
#include <span>
#include <string_view>

namespace psycles::luisa_backend::detail {

// Process-wide kernel recording option. Keep the default graph intact on
// backends without buffer-size queries. A single element is the sentinel
// for an unrequested light-pass buffer in the atomic wavefront path.
[[nodiscard]] inline bool optional_light_passes() noexcept {
  static const bool enabled = [] {
    const auto *value = std::getenv("PSYCLES_OPTIONAL_LIGHT_PASSES");
    return value && std::string_view{value} == "1";
  }();
  return enabled;
}

template<class Buffer, class Emit>
void with_optional_storage(const Buffer &buffer, Emit emit) noexcept {
  if (optional_light_passes()) {
    $if(buffer.size() > 1u) { emit(); };
  } else {
    emit();
  }
}

template<class Buffer, class Emit>
void with_light_storage(const Buffer &buffer, Emit emit) noexcept {
  with_optional_storage(buffer, emit);
}

// Geometric normals and object IDs share two float4 records, with depth
// in the unused W lane. In an atomic session that only needs Z, assign a
// separate lane to each pixel and omit both vector reductions.
struct DiagnosticPassStorage {
  bool vectors{};
  bool depth{};
  bool position{};

  [[nodiscard]] constexpr std::size_t slots(std::size_t pixels) const noexcept {
    // Preserve the legacy two-vector layout for Z, N and object IDs.
    // The position vector additionally carries first-surface coverage.
    if (vectors) return (position ? 3u : 2u) * pixels;
    return depth ? pixels / 4u + (pixels % 4u != 0u) : 1u;
  }
};

[[nodiscard]] inline DiagnosticPassStorage diagnostic_pass_storage(
    bool optional_staged, std::span<const contract::PassRequest> passes) noexcept {
  DiagnosticPassStorage storage;
  for (const auto &p : passes) {
    using contract::PassKind;
    storage.depth |= p.kind == PassKind::depth;
    storage.position |= p.kind == PassKind::position;
    storage.vectors |= p.kind == PassKind::geometric_normal || p.kind == PassKind::object_id;
  }
  storage.vectors |= storage.position || (storage.depth && !optional_staged);
  return storage;
}

// Depth, geometric normals and object IDs use diagnostic_aovs. Diffuse
// passes still need the denominator even without an explicit albedo request.
[[nodiscard]] inline std::size_t normal_albedo_slots(
    std::size_t pixels, bool optional_staged,
    std::span<const contract::PassRequest> passes) noexcept {
  const bool omit = optional_staged && !passes.empty() &&
      std::all_of(passes.begin(), passes.end(), [](const auto &pass) {
        using contract::PassKind;
        return pass.kind == PassKind::combined || pass.kind == PassKind::depth ||
               pass.kind == PassKind::geometric_normal || pass.kind == PassKind::object_id ||
               pass.kind == PassKind::position ||
               pass.kind == PassKind::sample_count ||
               pass.kind == PassKind::sppm_caustic ||
               pass.kind == PassKind::sppm_volume_caustic;
      });
  return omit ? 1u : pixels;
}

// The reservation and the session allocator use one layout. Count only
// image-dependent buffers here. Driver allocations and queues are separate.
struct FilmStoragePlan {
  std::size_t pixels{};
  std::size_t attributes{};
  std::size_t lights{};
  std::size_t raw_guiding{};
  std::size_t filtered_guiding{};
  DiagnosticPassStorage diagnostics{};

  [[nodiscard]] constexpr std::uint64_t bytes() const noexcept {
    const auto vectors = pixels + 2u * attributes + lights + raw_guiding +
                         diagnostics.slots(pixels);
    const auto scalars = pixels + 2u * filtered_guiding;
    return vectors * sizeof(luisa::float4) + scalars * sizeof(luisa::uint);
  }
};

[[nodiscard]] inline FilmStoragePlan plan_film_storage(
    std::size_t pixels, std::span<const contract::PassRequest> passes,
    bool optional_staged, bool volume_state, std::size_t light_buffers) noexcept {
  const bool omit_light = optional_staged && !passes.empty() &&
      std::all_of(passes.begin(), passes.end(), [](const auto &p) {
        using contract::PassKind;
        return p.kind == PassKind::combined || p.kind == PassKind::normal ||
               p.kind == PassKind::geometric_normal || p.kind == PassKind::albedo ||
               p.kind == PassKind::object_id || p.kind == PassKind::depth ||
               p.kind == PassKind::position ||
               p.kind == PassKind::sample_count ||
               p.kind == PassKind::sppm_caustic ||
               p.kind == PassKind::sppm_volume_caustic;
      });
  const bool omit_guiding = optional_staged && !volume_state;
  return {.pixels = pixels,
          .attributes = normal_albedo_slots(pixels, optional_staged, passes),
          .lights = omit_light ? 1u : pixels * light_buffers,
          .raw_guiding = omit_guiding ? 1u : pixels * volume_guiding::raw_pixel_stride,
          .filtered_guiding = omit_guiding ? 1u : pixels * volume_guiding::denoised_pixel_stride,
          .diagnostics = diagnostic_pass_storage(optional_staged, passes)};
}

// Normal and albedo have one element per window pixel. A one-element view is
// real storage for a one-pixel window, so compare against the Combined view.
template<class Buffer, class Emit>
void with_pixel_pass_storage(const Buffer &buffer, const Buffer &combined, Emit emit) noexcept {
  if (optional_light_passes()) {
    $if(buffer.size() == combined.size()) { emit(); };
  } else {
    emit();
  }
}

} // namespace psycles::luisa_backend::detail
