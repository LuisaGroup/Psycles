#include <psycles/render/spectra/spectrum.h>
#include <psycles/render/spectra/illuminant_atlas.h>
#include <algorithm>
#include <cstdlib>
#include <cstdio>
#include <stdexcept>
#include <string_view>

#include <utility>

namespace psycles::luisa_backend {

namespace detail {
[[nodiscard]] std::shared_ptr<const SpectrumPlugin>
make_srgb_spectrum_plugin() noexcept;
[[nodiscard]] std::shared_ptr<const SpectrumPlugin>
make_xyz3_spectrum_plugin() noexcept;
[[nodiscard]] std::shared_ptr<const SpectrumPlugin>
make_hero_4_spectrum_plugin() noexcept;
[[nodiscard]] std::shared_ptr<const SpectrumPlugin>
make_hero_8_spectrum_plugin() noexcept;
[[nodiscard]] std::shared_ptr<const SpectrumPlugin>
make_one_wavelength_spectrum_plugin() noexcept;
} // namespace detail

SpectrumTableCache::SpectrumTableCache(
    luisa::compute::Device device,
    contract::ShaderColorSpace color_space) noexcept
    : _device{std::move(device)},
      _default_stream{nullptr},
      _color_space{color_space} {}

SpectrumTableCache::SpectrumTableCache(
    luisa::compute::Device &device, luisa::compute::Stream &stream,
    contract::ShaderColorSpace color_space) noexcept
    : _device{device}, _default_stream{&stream}, _color_space{color_space} {}

const cycles_spectrum::SpectralTablesGpu &
SpectrumTableCache::ensure_base_tables(luisa::compute::Stream *upload_stream) {
  std::lock_guard lock{_mutex};
  if (!_host_tables) {
    _host_tables = cycles_spectrum::build_spectral_base_tables_host(_color_space);
  }
  if (!_gpu_tables) {
    _gpu_tables = std::make_shared<cycles_spectrum::SpectralTablesGpu>();
  }
  if (!_gpu_tables->cie_illuminant_buffer) {
    luisa::compute::Stream *target_stream =
        upload_stream != nullptr
            ? upload_stream
            : (_override_stream != nullptr ? _override_stream : _default_stream);
    if (target_stream != nullptr) {
      cycles_spectrum::upload_spectral_base_tables(
          _device, *target_stream, *_host_tables, *_gpu_tables);
    } else {
      auto tmp_stream = _device.create_stream();
      cycles_spectrum::upload_spectral_base_tables(
          _device, tmp_stream, *_host_tables, *_gpu_tables);
    }
  }
  return *_gpu_tables;
}

std::unique_ptr<const cycles_spectrum::SpectralTablesGpu>
SpectrumTableCache::make_hero_response(const contract::SpectralDetector &detector) {
  std::lock_guard lock{_mutex};
  if (!_host_tables) {
    _host_tables = cycles_spectrum::build_spectral_base_tables_host(_color_space);
  }
  const auto response =
      cycles_spectrum::build_detector_response_host(*_host_tables, detector);
  auto sensor = std::make_unique<cycles_spectrum::SpectralTablesGpu>();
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

const cycles_spectrum::SpectralTablesGpu &
SpectrumTableCache::ensure_xyz3_tables(
    luisa::compute::Stream *upload_stream,
    const std::shared_ptr<const contract::SpectralDetector> &detector) {
  std::lock_guard lock{_mutex};
  if (!_host_tables) {
    _host_tables = cycles_spectrum::build_spectral_base_tables_host(_color_space);
  }
  if (!_gpu_tables) {
    _gpu_tables = std::make_shared<cycles_spectrum::SpectralTablesGpu>();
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
  auto gpu = _gpu_tables;
  if (!gpu->xyz3_cdfinv_buffer) {
    _first_detector = detector;
  } else if (_first_detector != detector) {
    for (const auto &[id, found] : _other_detectors) {
      if (id == detector) { return *found; }
    }
    gpu = std::make_shared<cycles_spectrum::SpectralTablesGpu>();
    gpu->illuminants = _gpu_tables->illuminants;
  }
  if (!gpu->cie_illuminant_buffer) {
    cycles_spectrum::upload_spectral_base_tables(
        _device, resolve_stream(), *_host_tables, *gpu);
  }
  if (!gpu->xyz3_cdfinv_buffer) {
    if (detector) {
      auto channels = cycles_spectrum::build_xyz3_detector_host(*_host_tables, *detector);
      cycles_spectrum::upload_spectral_xyz3_tables(
          _device, resolve_stream(), channels, *gpu);
    } else {
      cycles_spectrum::upload_spectral_xyz3_tables(
          _device, resolve_stream(), *_host_tables, *gpu);
    }
    if (gpu != _gpu_tables) { _other_detectors.emplace_back(detector, gpu); }
  }
  return *gpu;
}

void SpectrumTableCache::ensure_illuminants(
    std::span<const io::LinearLightSpace> spaces,
    luisa::compute::Stream &stream) {
  if (spaces.empty()) { return; }
  std::lock_guard lock{_mutex};
  if (!_gpu_tables) {
    throw std::logic_error("Source illuminant requested before spectral tables");
  }
  if (_gpu_tables->illuminants) {
    if (!std::ranges::equal(_gpu_tables->illuminants->spaces, spaces)) {
      throw std::logic_error("Changed illuminant slots require a new scene cache");
    }
    return;
  }
  auto mode = cycles_spectrum::IlluminantFilter::exact;
  const auto *filter = std::getenv("PSYCLES_ILLUMINANT_FILTER");
  const auto name = std::string_view{filter ? filter : "exact"};
  if (name == "trilinear") {
    mode = cycles_spectrum::IlluminantFilter::trilinear;
  } else if (name != "exact") {
    throw std::invalid_argument("PSYCLES_ILLUMINANT_FILTER expects exact or trilinear");
  }
  auto atlas = std::make_shared<cycles_spectrum::IlluminantAtlas>();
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
  _gpu_tables->illuminants = std::move(atlas);
}

const cycles_spectrum::SpectralTablesGpu *
SpectrumTableCache::try_gpu_tables() const noexcept {
  std::lock_guard lock{_mutex};
  return _gpu_tables ? _gpu_tables.get() : nullptr;
}

bool SpectrumTableCache::has_gpu_tables() const noexcept {
  std::lock_guard lock{_mutex};
  return _gpu_tables && static_cast<bool>(_gpu_tables->cie_illuminant_buffer);
}

bool SpectrumTableCache::has_xyz3_gpu_tables() const noexcept {
  std::lock_guard lock{_mutex};
  return _gpu_tables && static_cast<bool>(_gpu_tables->xyz3_cdfinv_buffer);
}

std::shared_ptr<const SpectrumInstance> SpectrumTableCache::get_or_create(
    const contract::SpectrumConfig &config,
    luisa::compute::Stream *upload_stream) {
  const ConfigKey key{
      .kind = config.kind,
      .plugin_name = config.plugin_name,
      .lambda_min_nm = config.lambda_min_nm,
      .lambda_max_nm = config.lambda_max_nm,
      .detector = config.detector};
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

SpectrumRegistry::SpectrumRegistry() noexcept {
  _plugins.push_back(detail::make_srgb_spectrum_plugin());
  _plugins.push_back(detail::make_xyz3_spectrum_plugin());
  _plugins.push_back(detail::make_hero_4_spectrum_plugin());
  _plugins.push_back(detail::make_hero_8_spectrum_plugin());
  _plugins.push_back(detail::make_one_wavelength_spectrum_plugin());
}

SpectrumRegistry &SpectrumRegistry::instance() noexcept {
  static SpectrumRegistry registry;
  return registry;
}

void SpectrumRegistry::register_plugin(
    std::shared_ptr<const SpectrumPlugin> plugin) {
  LUISA_ASSERT(plugin != nullptr, "Cannot register null SpectrumPlugin.");
  std::lock_guard lock{_mutex};
  for (auto &existing : _plugins) {
    if (existing->name() == plugin->name()) {
      existing = std::move(plugin);
      return;
    }
  }
  _plugins.push_back(std::move(plugin));
}

std::shared_ptr<const SpectrumPlugin> SpectrumRegistry::find(
    std::string_view name) const noexcept {
  std::lock_guard lock{_mutex};
  for (const auto &p : _plugins) {
    if (p->name() == name) {
      return p;
    }
  }
  return nullptr;
}

std::shared_ptr<const SpectrumPlugin> SpectrumRegistry::find(
    const contract::SpectrumConfig &config) const noexcept {
  if (!config.plugin_name.empty()) {
    return find(config.plugin_name);
  }
  return find(default_spectrum_plugin_name(config.kind));
}

std::shared_ptr<SpectrumInstance> SpectrumRegistry::create(
    SpectrumTableCache &table_cache,
    const contract::SpectrumConfig &config) const {
  const auto plugin = find(config);
  if (!plugin) {
    LUISA_ERROR_WITH_LOCATION(
        "Unknown SpectrumPlugin requested: kind={} plugin_name='{}'.",
        static_cast<unsigned>(config.kind), config.plugin_name);
  }
  return plugin->create(table_cache, config);
}

std::string_view default_spectrum_plugin_name(
    contract::SpectrumKind kind) noexcept {
  switch (kind) {
    case contract::SpectrumKind::srgb:
      return "srgb";
    case contract::SpectrumKind::xyz3:
      return "xyz3";
    case contract::SpectrumKind::hero_4:
      return "hero_4";
    case contract::SpectrumKind::hero_8:
      return "hero_8";
    case contract::SpectrumKind::one_wavelength:
      return "one";
    case contract::SpectrumKind::custom:
      return "";
  }
  return "srgb";
}

} // namespace psycles::luisa_backend
