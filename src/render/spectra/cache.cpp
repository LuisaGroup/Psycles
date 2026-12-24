#include <psycles/render/spectra/cache.h>
#include <psycles/render/spectra/spectrum.h>
#include <psycles/render/spectra/illuminant_atlas.h>
#include <algorithm>
#include <cstdlib>
#include <cstdio>
#include <stdexcept>
#include <string_view>

#include <utility>

namespace psycles::render {

SpectrumCache::SpectrumCache(
    luisa::compute::Device device,
    scene::ShaderColorSpace color_space) noexcept
    : _device{std::move(device)},
      _default_stream{nullptr},
      _color_space{color_space} {}

SpectrumCache::SpectrumCache(
    luisa::compute::Device &device, luisa::compute::Stream &stream,
    scene::ShaderColorSpace color_space) noexcept
    : _device{device}, _default_stream{&stream}, _color_space{color_space} {}

const spectra::DeviceLut &
SpectrumCache::ensure_base_lut(luisa::compute::Stream *upload_stream) {
  std::lock_guard lock{_mutex};
  if (!_host_lut) {
    _host_lut = spectra::build_base_lut(_color_space);
  }
  if (!_device_lut) {
    _device_lut = std::make_shared<spectra::DeviceLut>();
  }
  if (!_device_lut->cie_illuminant_buffer) {
    luisa::compute::Stream *target_stream =
        upload_stream != nullptr
            ? upload_stream
            : (_override_stream != nullptr ? _override_stream : _default_stream);
    if (target_stream != nullptr) {
      spectra::upload_base_lut(
          _device, *target_stream, *_host_lut, *_device_lut);
    } else {
      auto tmp_stream = _device.create_stream();
      spectra::upload_base_lut(
          _device, tmp_stream, *_host_lut, *_device_lut);
    }
  }
  return *_device_lut;
}

std::unique_ptr<const spectra::DeviceLut>
SpectrumCache::make_hero_response(const scene::SpectralDetector &detector) {
  std::lock_guard lock{_mutex};
  if (!_host_lut) {
    _host_lut = spectra::build_base_lut(_color_space);
  }
  const auto response =
      spectra::build_detector_response_host(*_host_lut, detector);
  auto sensor = std::make_unique<spectra::DeviceLut>();
  sensor->spec_xyz_to_r = response.spec_xyz_to_r;
  sensor->spec_xyz_to_g = response.spec_xyz_to_g;
  sensor->spec_xyz_to_b = response.spec_xyz_to_b;
  sensor->cie_illuminant_buffer =
      _device.create_buffer<luisa::float4>(response.cie_illuminant.size());
  auto *stream = _override_stream ? _override_stream : _default_stream;
  std::optional<luisa::compute::Stream> local;
  if (!stream) {
    local.emplace(_device.create_stream());
    stream = &*local;
  }
  *stream << sensor->cie_illuminant_buffer.copy_from(
                 luisa::span<const luisa::float4>{response.cie_illuminant})
          << luisa::compute::synchronize();
  return sensor;
}

const spectra::DeviceLut &
SpectrumCache::ensure_xyz3_lut(
    luisa::compute::Stream *upload_stream,
    const std::shared_ptr<const scene::SpectralDetector> &detector) {
  std::lock_guard lock{_mutex};
  if (!_host_lut) {
    _host_lut = spectra::build_base_lut(_color_space);
  }
  if (!_device_lut) {
    _device_lut = std::make_shared<spectra::DeviceLut>();
  }
  luisa::compute::Stream *target_stream =
      upload_stream != nullptr
          ? upload_stream
          : (_override_stream != nullptr ? _override_stream : _default_stream);
  std::optional<luisa::compute::Stream> tmp_stream;
  auto resolve_stream = [&]() -> luisa::compute::Stream & {
    if (target_stream != nullptr) {
      return *target_stream;
    }
    if (!tmp_stream.has_value()) {
      tmp_stream.emplace(_device.create_stream());
    }
    return *tmp_stream;
  };
  auto gpu = _device_lut;
  if (!gpu->xyz3_cdfinv_buffer) {
    _first_detector = detector;
  } else if (_first_detector != detector) {
    for (const auto &[id, found] : _other_detectors) {
      if (id == detector) { return *found; }
    }
    gpu = std::make_shared<spectra::DeviceLut>();
    gpu->illuminants = _device_lut->illuminants;
  }
  if (!gpu->cie_illuminant_buffer) {
    spectra::upload_base_lut(
        _device, resolve_stream(), *_host_lut, *gpu);
  }
  if (!gpu->xyz3_cdfinv_buffer) {
    if (detector) {
      auto channels = spectra::build_xyz3_detector_host(*_host_lut, *detector);
      spectra::upload_xyz3_lut(
          _device, resolve_stream(), channels, *gpu);
    } else {
      spectra::upload_xyz3_lut(
          _device, resolve_stream(), *_host_lut, *gpu);
    }
    if (gpu != _device_lut) { _other_detectors.emplace_back(detector, gpu); }
  }
  return *gpu;
}

void SpectrumCache::ensure_illuminants(
    std::span<const io::LinearLightSpace> spaces,
    luisa::compute::Stream &stream) {
  if (spaces.empty()) { return; }
  std::lock_guard lock{_mutex};
  if (!_device_lut) {
    throw std::logic_error("Source illuminant requested before spectral tables");
  }
  if (_device_lut->illuminants) {
    if (!std::ranges::equal(_device_lut->illuminants->spaces, spaces)) {
      throw std::logic_error("Changed illuminant slots require a new scene cache");
    }
    return;
  }
  auto mode = spectra::IlluminantFilter::exact;
  const auto *filter = std::getenv("PSYCLES_ILLUMINANT_FILTER");
  const auto name = std::string_view{filter ? filter : "exact"};
  if (name == "trilinear") {
    mode = spectra::IlluminantFilter::trilinear;
  } else if (name != "exact") {
    throw std::invalid_argument("PSYCLES_ILLUMINANT_FILTER expects exact or trilinear");
  }
  auto atlas = std::make_shared<spectra::IlluminantAtlas>();
  atlas->upload(_device, stream, spaces, mode);
  if (std::getenv("PSYCLES_SPECTRUM_AUDIT")) {
    for (unsigned i = 0; i < spaces.size(); ++i) {
      std::fprintf(stderr, "PSYCLES_ILLUMINANT slot=%u profile=%u offset=%u "
                   "bytes=%zu filter=%s\n", i + 1u, static_cast<unsigned>(spaces[i]),
                   i * io::illuminants::entries, io::illuminants::entries * sizeof(luisa::float4),
                   name.data());
    }
  }
  for (const auto &[detector, gpu] : _other_detectors) {
    gpu->illuminants = atlas;
  }
  _device_lut->illuminants = std::move(atlas);
}

bool SpectrumCache::has_device_lut() const noexcept {
  std::lock_guard lock{_mutex};
  return _device_lut && static_cast<bool>(_device_lut->cie_illuminant_buffer);
}

bool SpectrumCache::has_xyz3_lut() const noexcept {
  std::lock_guard lock{_mutex};
  return _device_lut && static_cast<bool>(_device_lut->xyz3_cdfinv_buffer);
}

std::shared_ptr<const SpectrumInstance> SpectrumCache::get_or_create(
    const scene::SpectrumConfig &config,
    luisa::compute::Stream *upload_stream) {
  const ConfigKey &key = config;
  {
    std::lock_guard lock{_mutex};
    for (const auto &[k, inst] : _instances) {
      if (k == key) {
        return inst;
      }
    }
  }
  std::lock_guard create_lock{_create_mutex};
  {
    std::lock_guard lock{_mutex};
    for (const auto &[k, inst] : _instances) {
      if (k == key) {
        return inst;
      }
    }
  }
  _override_stream = upload_stream;
  auto created = SpectrumRegistry::instance().create(*this, config);
  _override_stream = nullptr;
  std::shared_ptr<const SpectrumInstance> shared = std::move(created);
  std::lock_guard lock{_mutex};
  for (const auto &[k, inst] : _instances) {
    if (k == key) {
      return inst;
    }
  }
  _instances.emplace_back(key, shared);
  return shared;
}

} // namespace psycles::render
