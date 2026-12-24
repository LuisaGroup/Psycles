#pragma once

#include "../path_kernel_builder.h"
#include "../path_kernel_caustics_manifold.h"
#include "../path_kernel_direct_light_task.h"
#include "path_kernel_film.h"

#include <psycles/luisa/cycles_path_state.h>
#include <psycles/luisa/volume_guiding.h>

#include <luisa/dsl/coro_func.h>
#include <luisa/dsl/sugar.h>

#include <cstdint>
#include <utility>

namespace psycles::luisa_backend::detail {

// Host-dispatch suspension helper: emits `$suspend(...)` when recording a
// coroutine scheduler (`is_coro == true`), and compiles to a host no-op when
// recording an unsplit megakernel loop (`is_coro == false`).
template <typename... Args>
inline void maybe_suspend(bool is_coro, Args &&...args) noexcept {
  if (is_coro) {
    $suspend(std::forward<Args>(args)...);
  }
}

// Host-polymorphic film sink abstraction selected at AST-recording time.
// Serial megakernel uses LocalRegisterFilmAccumulator (thread-local registers,
// zero global atomicAdd); detached GPU queues and per-sample wavefront kernels
// use AtomicBufferFilmAccumulator. Zero device virtual dispatch is generated.
class FilmAccumulator {
public:
  virtual ~FilmAccumulator() noexcept = default;

  virtual void accumulate_radiance(
      luisa::compute::Expr<std::uint32_t> pixel,
      luisa::compute::Expr<luisa::float3> contribution,
      luisa::compute::Expr<std::uint32_t> path_flags,
      luisa::compute::Expr<std::uint32_t> path_visibility,
      luisa::compute::Expr<std::uint32_t> path_depth,
      luisa::compute::Bool primary_volume_scatter_override = false) const noexcept = 0;

  virtual void accumulate_scattered_passes(
      luisa::compute::Expr<std::uint32_t> pixel,
      luisa::compute::Expr<luisa::float3> contribution,
      luisa::compute::Expr<std::uint32_t> flags,
      luisa::compute::Expr<luisa::float3> diffuse,
      luisa::compute::Expr<luisa::float3> glossy,
      luisa::compute::Bool direct) const noexcept = 0;
};

class LocalRegisterFilmAccumulator final : public FilmAccumulator {
private:
  PathSampleContext &_sample;

public:
  explicit LocalRegisterFilmAccumulator(PathSampleContext &sample) noexcept
      : _sample{sample} {}

  void accumulate_radiance(
      luisa::compute::Expr<std::uint32_t> pixel,
      luisa::compute::Expr<luisa::float3> contribution,
      luisa::compute::Expr<std::uint32_t> path_flags,
      luisa::compute::Expr<std::uint32_t> path_visibility,
      luisa::compute::Expr<std::uint32_t> path_depth,
      luisa::compute::Bool primary_volume_scatter_override = false) const noexcept override {
    static_cast<void>(pixel);
    _sample.accumulate_radiance_at_state(
        luisa::compute::Float3{contribution},
        luisa::compute::UInt{path_flags},
        luisa::compute::UInt{path_visibility},
        luisa::compute::UInt{path_depth},
        primary_volume_scatter_override);
  }

  void accumulate_scattered_passes(
      luisa::compute::Expr<std::uint32_t> pixel,
      luisa::compute::Expr<luisa::float3> contribution,
      luisa::compute::Expr<std::uint32_t> flags,
      luisa::compute::Expr<luisa::float3> diffuse,
      luisa::compute::Expr<luisa::float3> glossy,
      luisa::compute::Bool direct) const noexcept override {
    static_cast<void>(pixel);
    _sample.accumulate_scattered_light_at_state(
        luisa::compute::Float3{contribution},
        luisa::compute::UInt{flags},
        luisa::compute::Float3{diffuse},
        luisa::compute::Float3{glossy},
        direct);
  }
};

class AtomicBufferFilmAccumulator final : public FilmAccumulator {
private:
  const DirectLightTaskFilm &_film;
  bool _volume_guiding{false};

public:
  AtomicBufferFilmAccumulator(const DirectLightTaskFilm &film,
                              bool volume_guiding) noexcept
      : _film{film}, _volume_guiding{volume_guiding} {}

  void accumulate_radiance(
      luisa::compute::Expr<std::uint32_t> pixel,
      luisa::compute::Expr<luisa::float3> contribution,
      luisa::compute::Expr<std::uint32_t> path_flags,
      luisa::compute::Expr<std::uint32_t> path_visibility,
      luisa::compute::Expr<std::uint32_t> path_depth,
      luisa::compute::Bool primary_volume_scatter_override = false) const noexcept override {
    const luisa::compute::UInt px{pixel};
    atomic_accumulate_radiance(
        _film.combined, _film.volume_guiding_raw, px,
        px * volume_guiding::raw_pixel_stride, _volume_guiding,
        luisa::compute::UInt{path_flags},
        luisa::compute::UInt{path_visibility},
        luisa::compute::UInt{path_depth},
        luisa::compute::Float3{contribution},
        primary_volume_scatter_override);
  }

  void accumulate_scattered_passes(
      luisa::compute::Expr<std::uint32_t> pixel,
      luisa::compute::Expr<luisa::float3> contribution,
      luisa::compute::Expr<std::uint32_t> flags,
      luisa::compute::Expr<luisa::float3> diffuse,
      luisa::compute::Expr<luisa::float3> glossy,
      luisa::compute::Bool direct) const noexcept override {
    const luisa::compute::UInt px{pixel};
    atomic_accumulate_scattered_light_passes(
        _film.light_passes, px * light_pass_buffer_count,
        luisa::compute::Float3{contribution},
        luisa::compute::UInt{flags},
        luisa::compute::Float3{diffuse},
        luisa::compute::Float3{glossy},
        direct);
  }
};

inline void accumulate_direct_light_to_film(
    const FilmAccumulator &film,
    const luisa::compute::Var<DirectLightTaskCall> &task,
    luisa::compute::Expr<luisa::float3> contribution) noexcept {
  film.accumulate_radiance(task.pixel, contribution, task.path_flags,
                           task.path_visibility, task.path_depth);
  film.accumulate_scattered_passes(
      task.pixel, contribution, task.path_flags, task.diffuse_weight,
      task.glossy_weight, task.path_depth == 0u);
}

inline void accumulate_caustic_to_film(
    const FilmAccumulator &film,
    const luisa::compute::Var<CausticTaskCall> &task,
    luisa::compute::Expr<luisa::float3> contribution,
    luisa::compute::Expr<luisa::float3> receiver_diff_w,
    luisa::compute::Expr<luisa::float3> receiver_gloss_w) noexcept {
  film.accumulate_radiance(task.pixel, contribution, task.path_flags,
                           task.path_visibility, task.path_depth);
  const auto no_pass =
      (task.path_flags & cycles_path_state::flag_any_pass) == 0u;
  const auto pass_flags = luisa::compute::select(
      task.path_flags,
      task.path_flags | cycles_path_state::flag_surface_pass,
      no_pass);
  const auto pass_diff = luisa::compute::select(
      task.path_diffuse_weight, receiver_diff_w, no_pass);
  const auto pass_gloss = luisa::compute::select(
      task.path_glossy_weight, receiver_gloss_w, no_pass);
  film.accumulate_scattered_passes(
      task.pixel, contribution, pass_flags, pass_diff, pass_gloss, false);
}

} // namespace psycles::luisa_backend::detail
