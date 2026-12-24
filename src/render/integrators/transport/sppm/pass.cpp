#include "photon_map.h"
#include "../../../schedule/queues/warp_append_task_queue.h"

#include "../../../schedule/memory/ooc/accel_cache.h"
#include "../../../schedule/memory/ooc/instance_partition_cache.h"
#include "../../../sensors/film/accumulator.h"
#include "../../../schedule/memory/vt/cache.h"

#include <psycles/platform/lookup3.h>
#include <psycles/render/integrators/transport/state.h>

#include <algorithm>
#include <bit>
#include <cmath>
#include <stdexcept>

namespace psycles::render::detail {

using namespace luisa::compute;

std::shared_ptr<SppmPass> make_sppm_pass(
    const PathKernelConfig &path, const PathKernelExecutorConfig &options,
    bool record_pass, bool record_volume) {
    const bool volume = path.sppm.volume;
    if (!path.scene || !path.scene->has_caustics_casters ||
        (!path.scene->has_caustics_receivers && !volume) ||
        (!path.sppm.environment_only && !path.scene->has_caustics_lights &&
         !path.scene->photon_only_light_count) ||
        !path.scene->caustics_caster_triangles) {
        throw std::invalid_argument(
            "SPPM requires marked triangle casters, receivers or volume, and an enabled source");
    }
    if (path.sppm.environment_only) {
        if (!path.background_sampling || !path.scene->environment_in_light_distribution ||
            !path.scene->background_equal_area_frame || !path.next_event_estimation) {
            throw std::invalid_argument(
                "Environment SPPM requires NEE and a sampled, equal-area world map");
        }
        if (path.scene->has_caustics_lights || path.scene->photon_only_light_count ||
            path.sppm.guiding || path.sppm.ris_candidates != 1u) {
            throw std::invalid_argument(
                "Environment SPPM requires exclusive world selection without analytic RIS or guiding");
        }
    }
    if (record_volume && !volume) {
        throw std::invalid_argument("The volume photon pass requires volume caustics");
    }
    if (volume && (!path.volume_state || !path.scene->volume_metadata.has_volumes())) {
        throw std::invalid_argument("Volume caustics require an active medium and volume transport");
    }
    if (!path.sampler || path.path_trace_enabled) {
        throw std::invalid_argument("SPPM requires a complete path render");
    }
    if (!path.next_event_estimation && path.scene->has_caustics_lights) {
        throw std::invalid_argument("SPPM requires NEE for ordinary caustic emitters");
    }
    if (path.spectral_dimension() > 4u) {
        throw std::invalid_argument("SPPM photon storage supports at most four spectral lanes");
    }
    const auto r = path.sppm.initial_radius;
    if (!std::isfinite(r * r) || r * r <= 0.f || r <= 0.f ||
        std::max(path.sppm.photons_per_iteration, options.render_pixel_count) > (1u << 30u)) {
        throw std::invalid_argument("Invalid SPPM radius or photon domain");
    }
    const auto vr = path.sppm.volume_radius == 0.f ? r : path.sppm.volume_radius;
    if (volume && (!(vr > 0.f) || !std::isfinite(vr * vr * vr) || vr * vr * vr == 0.f)) {
        throw std::invalid_argument("Invalid SPPM volume radius");
    }
    return std::make_shared<CausticPhotonMap>(path, options, record_pass, record_volume);
}

CausticPhotonMap::CausticPhotonMap(const PathKernelConfig &path,
                                   const PathKernelExecutorConfig &options, bool record_pass,
                                   bool record_volume)
    : _scene{path.scene}, _settings{path.sppm},
      _photons{_settings.photons_per_iteration ? _settings.photons_per_iteration
                                             : options.render_pixel_count},
      _hash_mask{std::bit_ceil(_photons) - 1u},
      _scan_block_count{((_hash_mask + 1u) + kCsrScanBlock - 1u) / kCsrScanBlock},
      _ris_candidates{_settings.ris_candidates == 0u ? 1u : std::clamp(_settings.ris_candidates, 1u, 128u)},
      _progress{_scene->device.create_buffer<luisa::float2>(options.render_pixel_count)},
      _matches{_scene->device.create_buffer<luisa::uint>(options.render_pixel_count)},
      _cell_offsets{_scene->device.create_buffer<luisa::uint>(_hash_mask + 2u)},
      _sorted_hot{_scene->device.create_buffer<luisa::float4>(_photons)},
      _sorted_id{_scene->device.create_buffer<luisa::uint>(_photons)},
      _records{_scene->device.create_buffer<SppmPhotonCold>(_photons)},
      _unsorted_cell{_scene->device.create_buffer<luisa::uint>(_photons)},
      _unsorted_hot{_scene->device.create_buffer<luisa::float4>(_photons)},
      _cell_counts{_scene->device.create_buffer<luisa::uint>(_hash_mask + 1u)},
      _scan_block_sums{_scene->device.create_buffer<luisa::uint>(_scan_block_count)},
      _counters{_scene->device.create_buffer<luisa::uint>(counter_count)},
      _retry_a{_scene->device.create_buffer<luisa::uint>(_photons)},
      _retry_b{_scene->device.create_buffer<luisa::uint>(_photons)},
      _lights{_scene->device.create_buffer<luisa::uint>(
          std::max<std::size_t>(1u, _scene->light_count + _scene->photon_only_light_count))},
      _light_meta{_scene->device.create_buffer<luisa::float2>(
          std::max<std::size_t>(1u, _scene->light_count + _scene->photon_only_light_count))} {
    const auto pixels = options.render_pixel_count;
    const auto cell_count = _hash_mask + 1u;
    if (record_pass) {
        _radiance.emplace(_scene->device.create_buffer<luisa::float4>(pixels));
    }
    if (_settings.volume) {
        if (_settings.volume_radius == 0.f) { _settings.volume_radius = _settings.initial_radius; }
        _volume_cell_offsets.emplace(_scene->device.create_buffer<luisa::uint>(_hash_mask + 2u));
        _volume_sorted_hot.emplace(_scene->device.create_buffer<luisa::float4>(_photons));
        _volume_sorted_id.emplace(_scene->device.create_buffer<luisa::uint>(_photons));
        _volume_records.emplace(_scene->device.create_buffer<SppmVolumePhotonCold>(_photons));
        if (record_volume) {
            _volume_radiance.emplace(_scene->device.create_buffer<luisa::float4>(pixels));
        }
    }
    const std::uint32_t raw_blocks =
        _scene->caustics_caster_triangle_count > 0u
            ? (_scene->caustics_caster_triangle_count + kGuidingBlockTris - 1u) / kGuidingBlockTris
            : 0u;
    if (_settings.guiding && raw_blocks > 1u) {
        _block_count = raw_blocks;
        _super_count = (_block_count + kGuidingSuperBlocks - 1u) / kGuidingSuperBlocks;
        _prior_weights.emplace(_scene->device.create_buffer<float>(_block_count));
        _super_prior.emplace(_scene->device.create_buffer<float>(_super_count));
        const auto alloc_domain = [&]() {
            return GuidingDomainBuffers{
                .photon_block = _scene->device.create_buffer<luisa::uint>(_photons),
                .block_hits = _scene->device.create_buffer<luisa::uint>(_block_count),
                .block_emitted = _scene->device.create_buffer<luisa::uint>(_block_count),
                .domain_counts = _scene->device.create_buffer<luisa::uint>(2u),
                .block_ema = _scene->device.create_buffer<float>(_block_count),
                .block_weight = _scene->device.create_buffer<float>(_block_count),
                .super_ema = _scene->device.create_buffer<float>(_super_count),
                .super_cdf = _scene->device.create_buffer<float>(_super_count),
                .block_cdf = _scene->device.create_buffer<float>(_block_count),
                .block_prob = _scene->device.create_buffer<float>(_block_count),
                .totals = _scene->device.create_buffer<luisa::float4>(2u)};
        };
        if (_scene->has_caustics_receivers) { _guiding[0].emplace(alloc_domain()); }
        if (_settings.volume) { _guiding[1].emplace(alloc_domain()); }
    }
    if (_scene->caustics_caster_triangle_count > 0u &&
        (_settings.ris_candidates != 1u || _block_count > 0u)) {
        _caster_tri_cache.emplace(
            _scene->device.create_buffer<luisa::uint2>(_scene->caustics_caster_triangle_count));
    }
    const float r2 = _settings.initial_radius * _settings.initial_radius;
    Kernel1D clear = [&, cell_count, pixels, r2](UInt reset) noexcept {
        set_block_size(256u);
        const auto i = dispatch_x();
        $if(i < cell_count) { _cell_counts->write(i, 0u); };
        $if(i < _photons) { _unsorted_cell->write(i, ~0u); };
        $if(i < unsigned(counter_count)) { _counters->write(i, 0u); };
        $if(i < pixels) {
            $if(reset != 0u) {
                _progress->write(i, make_float2(0.f, r2));
                if (_radiance) { (*_radiance)->write(i, make_float4(0.f)); }
                if (_volume_radiance) { (*_volume_radiance)->write(i, make_float4(0.f)); }
            }
            $else {
                // Every vertex on one eye path sees the same radius. Apply
                // the update once at the next iteration (also across batches).
                const auto m = _matches->read(i);
                $if(m > 0u) {
                    const auto state = _progress->read(i);
                    const auto mf = m.cast<float>();
                    const auto n = state.x + (2.f / 3.f) * mf;
                    _progress->write(i, make_float2(n, state.y * n / (state.x + mf)));
                };
            };
            _matches->write(i, 0u);
        };
    };
    Kernel1D clear_domain_scratch = [&, cell_count]() noexcept {
        set_block_size(256u);
        const auto i = dispatch_x();
        $if(i < cell_count) { _cell_counts->write(i, 0u); };
        $if(i < _photons) { _unsorted_cell->write(i, ~0u); };
        $if(i == 0u) { _counters->write(unsigned(retry), 0u); };
    };
    Kernel1D clear_retry = [&]() noexcept { _counters->write(unsigned(retry), 0u); };
    Kernel1D csr_scan_blocks = [&, cell_count,
        ws = _scene->device.compute_warp_size()](BufferUInt offsets) noexcept {
        set_block_size(kCsrScanBlock);
        const auto b = block_x();
        const auto lane = thread_x();
        const auto idx = b * kCsrScanBlock + lane;
        UInt orig = 0u;
        $if(idx < cell_count) { orig = _cell_counts->read(idx); };
        const bool use_warp_scan =
            ws >= 16u && ws <= 64u && (kCsrScanBlock % ws) == 0u;
        if (use_warp_scan) {
            const auto num_warps = kCsrScanBlock / ws;
            std::uint32_t warp_shift = 0u;
            for (auto v = ws; v > 1u; v >>= 1u) { ++warp_shift; }
            const auto warp_id = lane >> warp_shift;
            const auto lane_id = lane & (ws - 1u);
            Shared<luisa::uint> warp_sums{num_warps + 1u};
            const auto w_prefix = warp_prefix_sum(orig);
            $if(lane_id == ws - 1u) {
                warp_sums[warp_id] = w_prefix + orig;
            };
            sync_block();
            $if(warp_id == 0u) {
                UInt v = 0u;
                $if(lane_id < num_warps) { v = warp_sums[lane_id]; };
                const auto wp = warp_prefix_sum(v);
                $if(lane_id < num_warps) { warp_sums[lane_id] = wp; };
                $if(lane_id == num_warps - 1u) {
                    warp_sums[num_warps] = wp + v;
                };
            };
            sync_block();
            const auto exclusive = warp_sums[warp_id] + w_prefix;
            const auto block_total = warp_sums[num_warps];
            $if(idx < cell_count) { offsets.write(idx, exclusive); };
            $if(lane == kCsrScanBlock - 1u) {
                _scan_block_sums->write(b, block_total);
            };
        } else {
            UInt val = orig;
            Shared<luisa::uint> sh{kCsrScanBlock};
            sh[lane] = val;
            sync_block();
            for (std::uint32_t offset = 1u; offset < kCsrScanBlock; offset <<= 1u) {
                UInt add = 0u;
                $if(lane >= offset) { add = sh[lane - offset]; };
                sync_block();
                val = val + add;
                sh[lane] = val;
                sync_block();
            }
            $if(idx < cell_count) { offsets.write(idx, val - orig); };
            $if(lane == kCsrScanBlock - 1u) { _scan_block_sums->write(b, val); };
        };
    };
    const auto scan_block_count = _scan_block_count;
    const auto top_tiles = (_scan_block_count + kCsrScanBlock - 1u) / kCsrScanBlock;
    Kernel1D csr_scan_tops = [&, cell_count, scan_block_count, top_tiles,
        ws = _scene->device.compute_warp_size()](BufferUInt offsets) noexcept {
        set_block_size(kCsrScanBlock);
        const auto lane = thread_x();
        UInt running_base = 0u;
        const bool use_warp_scan =
            ws >= 16u && ws <= 64u && (kCsrScanBlock % ws) == 0u;
        if (use_warp_scan) {
            const auto num_warps = kCsrScanBlock / ws;
            std::uint32_t warp_shift = 0u;
            for (auto v = ws; v > 1u; v >>= 1u) { ++warp_shift; }
            const auto warp_id = lane >> warp_shift;
            const auto lane_id = lane & (ws - 1u);
            Shared<luisa::uint> warp_sums{num_warps + 1u};
            $for(tile, top_tiles) {
                const auto s = tile * kCsrScanBlock + lane;
                UInt orig = 0u;
                $if(s < scan_block_count) { orig = _scan_block_sums->read(s); };
                const auto w_prefix = warp_prefix_sum(orig);
                $if(lane_id == ws - 1u) {
                    warp_sums[warp_id] = w_prefix + orig;
                };
                sync_block();
                $if(warp_id == 0u) {
                    UInt v = 0u;
                    $if(lane_id < num_warps) { v = warp_sums[lane_id]; };
                    const auto wp = warp_prefix_sum(v);
                    $if(lane_id < num_warps) { warp_sums[lane_id] = wp; };
                    $if(lane_id == num_warps - 1u) {
                        warp_sums[num_warps] = wp + v;
                    };
                };
                sync_block();
                const auto exclusive = warp_sums[warp_id] + w_prefix;
                const UInt tile_total = warp_sums[num_warps];
                $if(s < scan_block_count) {
                    _scan_block_sums->write(s, running_base + exclusive);
                };
                running_base = running_base + tile_total;
                sync_block();
            };
        } else {
            Shared<luisa::uint> sh{kCsrScanBlock};
            $for(tile, top_tiles) {
                const auto s = tile * kCsrScanBlock + lane;
                UInt orig = 0u;
                $if(s < scan_block_count) { orig = _scan_block_sums->read(s); };
                UInt val = orig;
                sh[lane] = val;
                sync_block();
                for (std::uint32_t offset = 1u; offset < kCsrScanBlock; offset <<= 1u) {
                    UInt add = 0u;
                    $if(lane >= offset) { add = sh[lane - offset]; };
                    sync_block();
                    val = val + add;
                    sh[lane] = val;
                    sync_block();
                }
                const UInt tile_total = sh[kCsrScanBlock - 1u];
                $if(s < scan_block_count) {
                    _scan_block_sums->write(s, running_base + (val - orig));
                };
                running_base = running_base + tile_total;
                sync_block();
            };
        };
        $if(lane == 0u) { offsets.write(cell_count, running_base); };
    };
    Kernel1D csr_add_offsets = [&, cell_count](BufferUInt offsets) noexcept {
        set_block_size(kCsrScanBlock);
        const auto idx = dispatch_x();
        $if(idx >= cell_count) { $return(); };
        const auto off = offsets.read(idx) + _scan_block_sums->read(block_x());
        offsets.write(idx, off);
        _cell_counts->write(idx, off);
    };
    Kernel1D csr_scatter = [&, ws = _scene->device.compute_warp_size()](
                               BufferFloat4 sorted_hot,
                               BufferUInt sorted_id) noexcept {
        set_block_size(kCsrScanBlock);
        const auto id = dispatch_x();
        $if(id >= _photons) { $return(); };
        const auto b = _unsorted_cell->read(id);
        $if(b != ~0u) {
            const auto dst = warp_atomic_alloc_slot(
                luisa::compute::Expr<luisa::compute::Buffer<luisa::uint>>{
                    _cell_counts},
                b, ws);
            sorted_hot.write(dst, _unsorted_hot->read(id));
            sorted_id.write(dst, id);
        };
    };
    _clear = _scene->device.compile(clear, options.shader_option);
    _clear_domain_scratch = _scene->device.compile(clear_domain_scratch, options.shader_option);
    _clear_retry = _scene->device.compile(clear_retry, options.shader_option);
    _csr_scan_blocks = _scene->device.compile(csr_scan_blocks, options.shader_option);
    _csr_scan_tops = _scene->device.compile(csr_scan_tops, options.shader_option);
    _csr_add_offsets = _scene->device.compile(csr_add_offsets, options.shader_option);
    _csr_scatter = _scene->device.compile(csr_scatter, options.shader_option);
    compile_guiding_kernels(path, options);
    compile_emitter(path, options);
}

void CausticPhotonMap::select_emitters(Stream &stream) {
    if (_settings.environment_only) {
        // The world is not an analytic light. The dedicated emitter kernel
        // uses the world CDF and never dereferences an analytic light slot.
        _light_indices.assign(1u, ~0u);
        _ris_candidates = 1u;
        LUISA_INFO("SPPM source=world photons={} radius={} caster_triangles={} objects={} volume={}",
                   _photons, _settings.initial_radius, _scene->caustics_caster_triangle_count,
                   _scene->caustics_caster_object_count, _settings.volume);
        return;
    }
    // Light indices are stable during a render. Re-evaluate the flags when
    // starting a new film so a lighting-only scene update is respected.
    const auto suffix = _scene->light_count + _scene->portal_count;
    const auto count = suffix + _scene->photon_only_light_count;
    std::vector<LightGpu> lights(count);
    stream << _scene->light_buffer.view(0u, count).copy_to(lights.data())
           << synchronize();
    _light_indices.clear();
    std::vector<luisa::float2> light_meta;
    for (luisa::uint i = 0u; i < count; ++i) {
        const auto &light = lights[i];
        if (i < suffix && (i >= _scene->light_count ||
                           (light.flags & light_flag_caustics) == 0u)) { continue; }
        if ((light.type != static_cast<unsigned>(scene::LightType::distant) &&
             light.type != static_cast<unsigned>(scene::LightType::area)) ||
            (light.flags & light_flag_constant_emission) == 0u) {
            throw std::invalid_argument("SPPM requires constant distant or area emitters");
        }
        _light_indices.emplace_back(i);
        const float luma = std::max(1.0e-6f,
            (0.2126f * std::abs(light_gpu_color(light).x) +
             0.7152f * std::abs(light_gpu_color(light).y) +
             0.0722f * std::abs(light_gpu_color(light).z)) * std::abs(light_gpu_power(light)));
        float sharpness = 1.0f;
        if (light.type == static_cast<unsigned>(scene::LightType::distant) && light_gpu_angle(light) > 0.0f) {
            sharpness = std::clamp(0.06f / std::max(std::sin(0.5f * light_gpu_angle(light)), 0.004f), 1.0f, 3.0f);
        }
        light_meta.emplace_back(luma, sharpness);
    }
    if (_light_indices.empty()) {
        throw std::invalid_argument("SPPM found no enabled caustic lights");
    }
    stream << _lights.view(0u, _light_indices.size()).copy_from(_light_indices.data())
           << _light_meta.view(0u, light_meta.size()).copy_from(light_meta.data());
    const std::uint32_t raw_blocks =
        _scene->caustics_caster_triangle_count > 0u
            ? (_scene->caustics_caster_triangle_count + kGuidingBlockTris - 1u) / kGuidingBlockTris
            : 0u;
    if (_settings.ris_candidates == 0u) {
        _ris_candidates = (_light_indices.size() > 1u || raw_blocks > 1u)
                              ? 8u
                              : 1u;
    } else {
        _ris_candidates = std::clamp(_settings.ris_candidates, 1u, 128u);
    }
    LUISA_INFO("SPPM photons={} initial_radius={} cells={} lights={} photon_only={} caster_triangles={}",
               _photons, _settings.initial_radius, _hash_mask + 1u,
               _light_indices.size(), _scene->photon_only_light_count,
               _scene->caustics_caster_triangle_count);
    if (_ris_candidates > 1u || _block_count > 0u) {
        LUISA_INFO("SPPM sampling ris_candidates={} guiding={} caster_blocks={} block_tris={} (configured_ris={})",
                   _ris_candidates, _block_count > 0u, _block_count, kGuidingBlockTris,
                   _settings.ris_candidates);
    }
}

Int3 CausticPhotonMap::cell(Float3 p) const noexcept {
    return floor(p * (0.5f / _settings.initial_radius)).cast<luisa::int3>();
}

UInt CausticPhotonMap::hash_cell(Int3 xyz) const noexcept {
    const auto v = xyz.bitcast<luisa::uint3>();
    return platform::lookup3::hash(v.x, v.y, v.z) & _hash_mask;
}

void CausticPhotonMap::count(Counter i, UInt n) const noexcept {
    if (_settings.statistics || i == unsupported) {
        _counters->atomic(static_cast<unsigned>(i)).fetch_add(n);
    }
}

void CausticPhotonMap::count_active(Counter i, const Bool &pred) const noexcept {
    if (!_settings.statistics && i != unsupported) { return; }
    if (_scene->device.compute_warp_size() > 1u) {
        const auto n = warp_active_count_bits(pred);
        $if((n > 0u) & warp_is_first_active_lane()) {
            _counters->atomic(static_cast<unsigned>(i)).fetch_add(n);
        };
    } else {
        $if(pred) { _counters->atomic(static_cast<unsigned>(i)).fetch_add(1u); };
    }
}

void CausticPhotonMap::build_domain_csr(Stream &stream, unsigned domain) {
    const bool vol = (domain != 0u) && _volume_cell_offsets.has_value();
    auto &offsets = vol ? *_volume_cell_offsets : _cell_offsets;
    auto &sorted_hot = vol ? *_volume_sorted_hot : _sorted_hot;
    auto &sorted_id = vol ? *_volume_sorted_id : _sorted_id;
    const auto scan_threads = _scan_block_count * kCsrScanBlock;
    stream << _csr_scan_blocks(offsets).dispatch(scan_threads)
           << _csr_scan_tops(offsets).dispatch(kCsrScanBlock)
           << _csr_add_offsets(offsets).dispatch(scan_threads)
           << _csr_scatter(sorted_hot, sorted_id).dispatch(_photons);
}

// The path attached to each photon counts actual interface events. At a
// merge the camera-side surface or volume scattering vertex is still open.
Bool CausticPhotonMap::within_depth(const PathSampleContext &sample, UInt4 depth) const noexcept {
    const auto &p = sample.invocation.parameters;
    return (sample.path_depth + depth.x + depth.y < p.max_bounces) &
           (sample.transmission_depth + depth.x <= p.max_transmission_bounces) &
           (sample.glossy_depth + depth.y <= p.max_glossy_bounces) &
           (sample.transparent_depth + depth.z <= p.transparent_max_bounces);
}

Float3 CausticPhotonMap::photon_radiance(PathSampleContext &sample,
                                         const SampledSpectrum &flux) const noexcept {
    if (sample.is_spectral() && (_scene->has_dispersive_materials ||
                                 sample.invocation.config.xyz3_force_collapse)) {
        // A refracted light subpath is sampled at the camera iteration's
        // hero wavelength. Collapse only this connection on a COPY of the
        // eye state, retaining XYZ3's eye-side MIS and the camera PDF once.
        // Never alter the PT continuation, even for an empty photon gather.
        auto eye = sample.throughput;
        auto state = sample.spectrum_state;
        UInt flags = sample.path_flags;
        const auto &spec = sample.spectrum();
        const auto swl = sample.effective_wavelengths();
        spec.collapse_to_hero(eye, state, swl, flags, spec.to_eval_order(flux, swl).hero());
        return spec.to_rgb(eye, spec.reconstruct_wavelengths(state, flags));
    }
    return sample.spectrum_to_rgb(sample.throughput * flux);
}

void CausticPhotonMap::gather(DirectLightingContext &lighting) const noexcept {
    if (!_scene->has_caustics_receivers) { return; }
    auto &sample = lighting.bounce.sample;
    sample.path_flags &= ~integrators::transport::state::flag_photon_visible_point;
    const auto &s = lighting.surface;
    const auto &params = sample.invocation.parameters;
    const auto flags = s.cycles_object_flags
                           ? *s.cycles_object_flags
                           : _scene->cycles_svm->objects->object_flag_buffer->read(s.cycles_object_index);
    const auto receiver = (flags & unsigned(compiler::cycles_svm::SD_OBJECT_CAUSTICS_RECEIVER)) != 0u;
    const auto continuous = (lighting.shading.cycles_surface_runtime_flags &
                             shaders::closure::runtime_bsdf_has_eval) != 0u;
    const auto pixel = sample.invocation.pixel;
    // A return to a receiver through a later volume or diffuse bounce
    // represents a different path. Include it, also for photon-only lights.
    $if(receiver & !s.is_curve & continuous &
        (sample.path_depth + 1u < params.max_bounces) &
        ((sample.transmission_depth < params.max_transmission_bounces) |
         (sample.glossy_depth < params.max_glossy_bounces))) {
        sample.path_flags |= integrators::transport::state::flag_photon_visible_point;
        const auto state = _progress->read(pixel);
        const auto p = s.hit_position;
        const auto radius = sqrt(state.y);
        const auto lo = cell(p - make_float3(radius));
        const auto hi = cell(p + make_float3(radius));
        auto flux = sample.spectrum().zero();
        Float3 diff = make_float3(0.f);
        Float3 gloss = make_float3(0.f);
        UInt m = 0u;
        // Cell width is twice the initial radius. Filter purely on the 16-byte
        // contiguous hot records first; only passing photons fetch cold fields.
        $for(k, 8u) {
            const auto c = lo + make_uint3(k & 1u, (k >> 1u) & 1u, (k >> 2u) & 1u).cast<luisa::int3>();
            $if(any(c > hi)) { $continue; };
            const auto bucket = hash_cell(c);
            const auto begin = _cell_offsets->read(bucket);
            const auto end = _cell_offsets->read(bucket + 1u);
            $for(off, end - begin) {
                const auto idx = begin + off;
                const auto hot = _sorted_hot->read(idx);
                const auto hp = hot.xyz();
                const auto r = p - hp;
                $if((hot.w.bitcast<unsigned>() != s.cycles_object_index) |
                    (dot(r, r) > state.y) |
                    any(cell(hp) != c)) { $continue; };
                const auto curr_id = _sorted_id->read(idx);
                const auto h = _records->read(curr_id);
                const auto incoming = h->incoming_flags.xyz();
                const auto cosine = dot(s.geometric_normal, incoming);
                $if(!within_depth(sample, h->path) |
                    (dot(s.geometric_normal, h->normal_pad.xyz()) <= 0.f) |
                    (cosine <= 0.f)) { $continue; };
                // evaluate_light returns f * cos(theta); photon density is
                // already measured per unit receiver area.
                const auto bs = lighting.shading.evaluate_light(
                    sample.invocation, s.surface_tag, s.point, incoming,
                    s.path_surface_query, h->incoming_flags.w.bitcast<unsigned>());
                const auto flux_c = sample.spectrum_canon_from_chunk0(h->flux);
                const auto f = sample.is_spectral()
                                   ? sample.spectrum_from_eval(bs.spectral_f.value_or(sample.spectrum().zero()))
                                   : SampledSpectrum::from_vec3(bs.f);
                flux += flux_c * f * (1.f / cosine);
                diff += bs.diffuse_f * h->flux.xyz() / cosine;
                gloss += bs.glossy_f * h->flux.xyz() / cosine;
                if (_guiding[0]) {
                    const auto pb = _guiding[0]->photon_block->read(curr_id);
                    Bool newly_marked = false;
                    $if((pb & 0x80000000u) == 0u) {
                        const auto old_pb = _guiding[0]->photon_block->atomic(curr_id).fetch_or(0x80000000u);
                        $if((old_pb & 0x80000000u) == 0u) {
                            warp_atomic_histogram_add(
                                luisa::compute::Expr<
                                    luisa::compute::Buffer<luisa::uint>>{
                                    _guiding[0]->block_hits},
                                old_pb & 0x7fffffffu,
                                _scene->device.compute_warp_size());
                            newly_marked = true;
                        };
                    };
                    if (_scene->device.compute_warp_size() > 1u) {
                        const auto hit_count = warp_active_count_bits(newly_marked);
                        $if((hit_count > 0u) & warp_is_first_active_lane()) {
                            _guiding[0]->domain_counts->atomic(0u).fetch_add(hit_count);
                        };
                    } else {
                        $if(newly_marked) {
                            _guiding[0]->domain_counts->atomic(0u).fetch_add(1u);
                        };
                    }
                }
                m += 1u;
            };
        };
        // The same lanes contribute all three counters. Include empty
        // gathers in the visible point count and elect one writer once.
        if (_settings.statistics) {
            if (_scene->device.compute_warp_size() > 1u) {
                const auto points = warp_active_count_bits(true);
                const auto nonempty = warp_active_count_bits(m != 0u);
                const auto hits = warp_active_sum(m);
                $if(warp_is_first_active_lane()) {
                    count(visible, points);
                    count(gathers, nonempty);
                    count(merged, hits);
                };
            } else {
                count(visible);
                $if(m != 0u) {
                    count(gathers);
                    count(merged, m);
                };
            }
        }
        $if(m > 0u) {
            // N' = N + gamma M. Tau' = (Tau + Phi) R'^2 / R^2.
            // Dividing through by R'^2 leaves the old accumulated film plus
            // Phi/R^2. The normal film average supplies 1 / iteration_count.
            _matches->write(pixel, _matches->read(pixel) + m);
            const auto rgb = photon_radiance(sample, flux *
                (1.f / (3.141592653589793f * state.y * float(_photons))));
            const auto no_pass = (sample.path_flags & integrators::transport::state::flag_any_pass) == 0u;
            const auto ratio = diff / max(diff + gloss, make_float3(1.e-30f));
            // Each pixel owns a single camera path in this iteration.
            if (_radiance) {
                (*_radiance)->write(pixel, (*_radiance)->read(pixel) + make_float4(rgb, 0.f));
            }
            sample.accumulate_radiance(rgb);
            sample.accumulate_scattered_light_at_state(
                rgb, select(sample.path_flags,
                            sample.path_flags | integrators::transport::state::flag_surface_pass, no_pass),
                select(sample.path_diffuse_weight, ratio, no_pass),
                select(sample.path_glossy_weight, 1.f - ratio, no_pass), false);
        };
    };
}

void CausticPhotonMap::render(const PathKernelExecutor &executor, Stream &stream,
                              const PathKernelDispatch &dispatch, bool reset_film) {
    _needs_clear |= reset_film;
    if (_needs_clear) { select_emitters(stream); }
    auto camera = dispatch;
    camera.samples = 1u;
    for (std::uint32_t i = 0u; i < dispatch.samples; ++i) {
        camera.sample_first = dispatch.sample_first + i;
        const bool iter_reset = _needs_clear;
        const auto clear_count = std::max({static_cast<unsigned>(counter_count),
            _hash_mask + 1u, _photons, static_cast<unsigned>(_progress.size())});
        stream << _clear(iter_reset ? 1u : 0u).dispatch(clear_count);
        _needs_clear = false;
        if (_init_prior && (!_prior_initialized || iter_reset)) {
            const auto init_blocks = _block_count > 0u
                ? _block_count
                : ((_scene->caustics_caster_triangle_count + kGuidingBlockTris - 1u) / kGuidingBlockTris);
            stream << (*_init_prior)(camera.parameters).dispatch(init_blocks * kGuidingBlockTris);
            _prior_initialized = true;
        }
        if (_settings.guiding && _block_count > 0u) {
            update_guiding_cdfs(stream, camera.parameters, iter_reset);
        }
        std::array<luisa::uint, counter_count> counters{};
        // Each domain commits only once per photon. A missing volume-shadow
        // page can never replay an already published surface record.
        const auto emit = [&](unsigned domain) {
            if (domain != 0u && _scene->has_caustics_receivers) {
                stream << _clear_domain_scratch().dispatch(std::max(_hash_mask + 1u, _photons));
            }
            auto *input = &_retry_a;
            auto *output = &_retry_b;
            std::uint32_t pending = _photons;
            std::uint32_t rounds = 0u;
            // A failed attempt publishes neither a photon nor an estimator
            // weight. Replay the same random stream after the exact page arrives.
            while (pending != 0u) {
                if (rounds > 0u) {
                    stream << _clear_retry().dispatch(1u);
                }
                stream << _emit(camera.parameters, camera.sample_first, _lights, _light_meta,
                                static_cast<unsigned>(_light_indices.size()), *input, *output,
                                rounds, pending, domain, _ris_candidates).dispatch(pending)
                       << _counters.copy_to(counters.data()) << synchronize();
                if (counters[unsupported]) {
                    throw std::runtime_error("SPPM encountered an unsupported caster closure");
                }
                pending = counters[retry];
                if (!pending) { break; }
                if (++rounds > 256u) {
                    throw std::runtime_error("SPPM could not make the required VT or geometry pages resident");
                }
                if (_scene->virtual_texture_cache) { _scene->virtual_texture_cache->service_aux_misses(stream); }
                if (_scene->ooc_accel_cache) { _scene->ooc_accel_cache->service_aux_misses(stream); }
                if (_scene->ooc_instance_partition_cache) {
                    _scene->ooc_instance_partition_cache->service_aux_misses(stream);
                }
                std::swap(input, output);
            }
            build_domain_csr(stream, domain);
            return rounds;
        };
        const auto rounds = _scene->has_caustics_receivers ? emit(0u) : 0u;
        const auto volume_rounds = _settings.volume ? emit(1u) : 0u;
        executor.dispatch(stream, camera);
        if (_settings.statistics) {
            stream << _counters.copy_to(counters.data()) << synchronize();
            LUISA_INFO("SPPM iteration={} emitted={} through={} receiver_hits={} photons={} "
                       "visible_points={} nonempty={} merged={} replays={}",
                       camera.sample_first, _scene->has_caustics_receivers ? _photons : 0u, counters[refracted],
                       counters[found_receiver], counters[deposited], counters[visible],
                       counters[gathers], counters[merged], rounds);
            LUISA_INFO("SPPM paths iteration={} reflection_paths={} multiple_interfaces={} volume_multiple={}",
                       camera.sample_first, counters[reflected], counters[multi], counters[volume_multi]);
            if (_settings.volume) {
                LUISA_INFO("SPPM volume iteration={} emitted={} through={} in_medium={} photons={} "
                           "attenuated={} visible_points={} nonempty={} merged={} replays={}",
                           camera.sample_first, _photons, counters[volume_through],
                           counters[volume_points], counters[volume_stored], counters[volume_attenuated],
                           counters[volume_visible], counters[volume_gathers],
                           counters[volume_merged], volume_rounds);
            }
        }
    }
}

} // namespace psycles::render::detail
