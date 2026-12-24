#pragma once

#include <psycles/io/linear_light.h>
#include <psycles/render/spectra/lut.h>

#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <utility>
#include <vector>

namespace psycles::render {

class SpectrumInstance;

// Per-scene thread-safe spectral LUT builder and lazy GPU upload cache.
// Guarantees zero GPU buffer allocations/uploads when only `srgb` is used.
class SpectrumCache final {
private:
  using ConfigKey = scene::SpectrumConfig;

  luisa::compute::Device _device;
  luisa::compute::Stream *_default_stream{nullptr};
  luisa::compute::Stream *_override_stream{nullptr};
  scene::ShaderColorSpace _color_space;
  mutable std::mutex _mutex;
  mutable std::mutex _create_mutex;
  std::optional<spectra::HostLut> _host_lut;
  std::shared_ptr<spectra::DeviceLut> _device_lut;
  // A device scene normally uses one detector. If a render session switches
  // sensor, keep the previously compiled instance and its tables immutable.
  using Detector = std::shared_ptr<const scene::SpectralDetector>;
  Detector _first_detector;
  std::vector<std::pair<Detector, std::shared_ptr<spectra::DeviceLut>>>
      _other_detectors;
  std::vector<std::pair<ConfigKey, std::shared_ptr<const SpectrumInstance>>>
      _instances;

public:
  SpectrumCache(luisa::compute::Device device,
                     scene::ShaderColorSpace color_space = {}) noexcept;
  SpectrumCache(luisa::compute::Device &device,
                     luisa::compute::Stream &stream,
                     scene::ShaderColorSpace color_space = {}) noexcept;

  void ensure_illuminants(std::span<const io::LinearLightSpace> spaces,
                          luisa::compute::Stream &stream);
  [[nodiscard]] luisa::compute::Device &device() noexcept { return _device; }
  [[nodiscard]] luisa::compute::Stream *default_stream() noexcept {
    return _default_stream;
  }
  [[nodiscard]] const scene::ShaderColorSpace &color_space() const noexcept {
    return _color_space;
  }

  [[nodiscard]] const spectra::DeviceLut &ensure_base_lut(
      luisa::compute::Stream *upload_stream = nullptr);
  // The cached spectrum instance owns this film-only lookup. Do not change
  // the shared transport or source tables when switching camera response.
  [[nodiscard]] std::unique_ptr<const spectra::DeviceLut>
  make_hero_response(const scene::SpectralDetector &detector);
  [[nodiscard]] const spectra::DeviceLut &ensure_xyz3_lut(
      luisa::compute::Stream *upload_stream = nullptr,
      const std::shared_ptr<const scene::SpectralDetector> &detector = {});
  [[nodiscard]] bool has_device_lut() const noexcept;
  [[nodiscard]] bool has_xyz3_lut() const noexcept;

  [[nodiscard]] std::shared_ptr<const SpectrumInstance> get_or_create(
      const scene::SpectrumConfig &config,
      luisa::compute::Stream *upload_stream = nullptr);
};

} // namespace psycles::render
