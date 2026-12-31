/* SPDX-FileCopyrightText: 2026 Psycles Contributors
 *
 * SPDX-License-Identifier: Apache-2.0 */

#pragma once

#include <psycles/platform/host_profiler.h>
#include <luisa/core/logging.h>
#include "../sensors/film/grid.h"
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdlib>
#include <memory>
#include <string_view>
#include <optional>
#include <vector>

namespace psycles::render::detail {

// Only complete-frame clients opt in. One underlying session owns the
// compiled executors, queues, film buffers, scene and texture cache. The
// caller sees one begin/end pair and disjoint, absolute pass rectangles.
class TiledFrameSession final : public scene::RenderSession {
  class WindowSink final : public scene::OutputSink {
    scene::OutputSink &_out;
    std::vector<float> _packed;

    // Measure the rectangle delivered to the client, after clipping halo
    // and padding. The per-sample audit covers the larger work window.
    void publish(const scene::PassTile &tile) {
      _out.write(tile);
      if (tile.pass.kind != scene::PassKind::combined) return;
      if (const auto *audit = std::getenv("PSYCLES_SAMPLE_AUDIT");
          audit && std::string_view{audit} == "1") {
        const auto &r = tile.window;
        LUISA_INFO("Film output: combined x={} y={} width={} height={} full={}x{}",
                   r.x, r.y, r.width, r.height, tile.full_extent.width, tile.full_extent.height);
      }
    }

  public:
    scene::PixelWindow core{};
    bool failed{};
    explicit WindowSink(scene::OutputSink &out) : _out{out} {}
    void begin(const scene::RenderSettings &) override {}
    void end(bool cancelled) override { failed |= cancelled; }

    void write(const scene::PassTile &pass) override {
      const auto &work = pass.window;
      const auto channels = pass.pass.channels;
      if (!channels || core.x < work.x || core.y < work.y ||
          core.width > work.width || core.height > work.height ||
          core.x - work.x > work.width - core.width ||
          core.y - work.y > work.height - core.height ||
          pass.pixels.size() != std::size_t{work.width} * work.height * channels) {
        failed = true;
        return;
      }
      if (core.width == work.width && core.height == work.height) {
        publish(pass);
        return;
      }
      const auto row = std::size_t{core.width} * channels;
      const auto stride = std::size_t{work.width} * channels;
      const auto offset = (core.y - work.y) * stride + std::size_t{core.x - work.x} * channels;
      _packed.resize(row * core.height);
      for (std::uint32_t y = 0; y < core.height; ++y) {
        std::copy_n(pass.pixels.data() + offset + y * stride, row, _packed.data() + y * row);
      }
      publish({pass.pass, core, pass.full_extent, _packed});
    }
  };

  FilmGrid _grid;
  std::uint32_t _spp;
  scene::RenderSettings _settings;
  std::unique_ptr<scene::RenderSession> _session;
  std::atomic_bool _cancelled{};
  bool _submitted{};
  bool _compatible{true};
  std::optional<scene::RenderSampleTimings> _timings;

  [[nodiscard]] scene::RenderSettings window_settings(std::uint64_t i) const {
    auto s = _settings;
    s.window = _grid.tile(i).work;
    return s;
  }

public:
  TiledFrameSession(FilmGrid grid, std::uint32_t spp, const scene::RenderSettings &settings,
                    std::unique_ptr<scene::RenderSession> first)
      : _grid{grid}, _spp{spp}, _settings{settings}, _session{std::move(first)} {}

  void cancel() noexcept override {
    _cancelled.store(true);
    _session->cancel();
  }
  void reset(const scene::RenderSettings &settings) override {
    _cancelled.store(false);
    _submitted = false;
    _timings.reset();
    // The allocation and support radius were negotiated at compile time.
    // A different camera raster or path model needs a new batch session.
    const auto &i = settings.integrator;
    const auto &initial = _settings.integrator;
    _compatible = settings.full_extent.width == _settings.full_extent.width &&
                  settings.full_extent.height == _settings.full_extent.height &&
                  i.spectrum == initial.spectrum &&
                  i.nee_ris_adaptive == initial.nee_ris_adaptive &&
                  i.nee_ris_candidates == initial.nee_ris_candidates &&
                  i.integrator_config == initial.integrator_config &&
                  i.caustics_solver == initial.caustics_solver;
    if (_compatible) {
      _settings = settings;
      _session->reset(window_settings(0u));
    }
  }
  [[nodiscard]] std::uint64_t executor_build_count() const noexcept override {
    return _session->executor_build_count();
  }
  [[nodiscard]] std::optional<scene::RenderSampleTimings>
  last_render_timings() const noexcept override { return _timings; }

  bool render_samples(const scene::SampleRange &samples, scene::OutputSink &out) override {
    [[maybe_unused]] auto zone = platform::host_profiler::zone("psycles.session.tiled_frame");
    const auto window = _settings.window.width && _settings.window.height
        ? _settings.window : scene::PixelWindow{0u, 0u, _settings.full_extent.width, _settings.full_extent.height};
    const auto &w = _grid.window;
    if (!_compatible || _submitted || _cancelled.load() || samples.first || samples.offset ||
        samples.count != _spp || samples.total != _spp ||
        window.x != w.x || window.y != w.y || window.width != w.width || window.height != w.height) return false;
    _submitted = true;
    using Clock = std::chrono::steady_clock;
    const auto start = Clock::now();
    scene::RenderSampleTimings total{};
    bool timed = true;
    WindowSink sink{out};
    out.begin(_settings);
    for (std::uint64_t i = 0; i < _grid.count(); ++i) {
      [[maybe_unused]] auto tile_zone = platform::host_profiler::zone("psycles.session.tile");
      if (i && !_cancelled.load()) _session->reset(window_settings(i));
      sink.core = _grid.tile(i).output;
      if (_cancelled.load() || !_session->render_samples(samples, sink) ||
          sink.failed || _cancelled.load()) {
        out.end(true);
        return false;
      }
      if (const auto t = _session->last_render_timings()) {
        total.integration_seconds += t->integration_seconds;
        total.pass_output_seconds += t->pass_output_seconds;
      } else timed = false;
    }
    out.end(false);
    total.render_call_seconds = std::chrono::duration<double>(Clock::now() - start).count();
    if (timed) _timings = total;
    return true;
  }
};

} // namespace psycles::render::detail
