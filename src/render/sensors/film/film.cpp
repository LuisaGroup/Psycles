#include "light_pass.h"
#include "film.h"
#include "optional_light_passes.h"

#include <cstdlib>
#include <string_view>
#include <utility>

namespace psycles::render::detail {

namespace {

thread_local std::uint32_t g_scoped_film_atomic_warp_agg_mode = 0u;

// OPT-10: Lightweight same-pixel warp aggregation for wavefront atomic film
// accumulation. Controlled by PSYCLES_FILM_ATOMIC_WARP_AGG if set; otherwise
// uses the scoped pixel-order default (mode 2 for tile-spp / drain-spp where
// adjacent lanes share a pixel, mode 0 for current / plane where adjacent
// lanes hit distinct pixels):
//   0 = disabled (direct per-lane atomics)
//   1 = warp_active_all_equal(index) fast path
//   2 = all_equal fast path + active-lane safe (lane ^ 1u) paired reduction
[[nodiscard]] std::uint32_t film_atomic_warp_agg_mode() noexcept {
    static const std::uint32_t env_override = []() noexcept -> std::uint32_t {
        const auto *value = std::getenv("PSYCLES_FILM_ATOMIC_WARP_AGG");
        if (value == nullptr) {
            return ~std::uint32_t{0u};
        }
        const std::string_view sv{value};
        if (sv == "0") {
            return 0u;
        }
        if (sv == "1") {
            return 1u;
        }
        if (sv == "2") {
            return 2u;
        }
        return ~std::uint32_t{0u};
    }();
    return env_override != ~std::uint32_t{0u}
               ? env_override
               : g_scoped_film_atomic_warp_agg_mode;
}

template<typename EmitPair>
void emit_film_pair_reduced_lane(const UInt &index,
                                 EmitPair &&emit_pair) noexcept {
    const auto active_mask = luisa::compute::warp_active_bit_mask(true);
    const auto lane = luisa::compute::warp_lane_id();
    const auto partner = lane ^ 1u;
    const auto word = select(active_mask.x, active_mask.y, (lane & 32u) != 0u);
    const auto partner_active = ((word >> (partner & 31u)) & 1u) != 0u;
    const auto safe_partner = select(lane, partner, partner_active);
    const auto partner_index = luisa::compute::warp_read_lane(index, safe_partner);
    const auto pair_match = partner_active & (partner_index == index);
    const auto is_even = (lane & 1u) == 0u;
    emit_pair(safe_partner, pair_match, is_even);
}

}// namespace

ScopedFilmAtomicWarpAggGuard::ScopedFilmAtomicWarpAggGuard(
    std::uint32_t mode) noexcept
    : _previous{g_scoped_film_atomic_warp_agg_mode} {
    g_scoped_film_atomic_warp_agg_mode = mode;
}

ScopedFilmAtomicWarpAggGuard::~ScopedFilmAtomicWarpAggGuard() noexcept {
    g_scoped_film_atomic_warp_agg_mode = _previous;
}

void atomic_accumulate_float4(const BufferFloat4 &buffer, const UInt &index,
                       const Float4 &value) noexcept {
    const auto emit_direct = [&](const Float4 &v) noexcept {
        auto destination = buffer.atomic(index);
        $if(v.x != 0.0f) { destination.x.fetch_add(v.x); };
        $if(v.y != 0.0f) { destination.y.fetch_add(v.y); };
        $if(v.z != 0.0f) { destination.z.fetch_add(v.z); };
        $if(v.w != 0.0f) { destination.w.fetch_add(v.w); };
    };
    $if(any(value != make_float4(0.0f))) {
        const auto mode = film_atomic_warp_agg_mode();
        if (mode == 0u) {
            emit_direct(value);
        } else {
            $if(luisa::compute::warp_active_all_equal(index)) {
                const auto sum = luisa::compute::warp_active_sum(value);
                $if(luisa::compute::warp_is_first_active_lane()) {
                    emit_direct(sum);
                };
            } $else {
                if (mode >= 2u) {
                    emit_film_pair_reduced_lane(
                        index, [&](const UInt &safe_partner,
                                   const Bool &pair_match,
                                   const Bool &is_even) noexcept {
                            const auto partner_value =
                                luisa::compute::warp_read_lane(value, safe_partner);
                            $if(!pair_match | is_even) {
                                emit_direct(select(value, value + partner_value, pair_match));
                            };
                        });
                } else {
                    emit_direct(value);
                }
            };
        }
    };
}

void atomic_accumulate_float3(const BufferFloat4 &buffer, const UInt &index,
                       const Float3 &value) noexcept {
    const auto emit_direct = [&](const Float3 &v) noexcept {
        auto destination = buffer.atomic(index);
        destination.x.fetch_add(v.x);
        destination.y.fetch_add(v.y);
        destination.z.fetch_add(v.z);
    };
    $if(any(value != make_float3(0.0f))) {
        const auto mode = film_atomic_warp_agg_mode();
        if (mode == 0u) {
            emit_direct(value);
        } else {
            $if(luisa::compute::warp_active_all_equal(index)) {
                const auto sum = luisa::compute::warp_active_sum(value);
                $if(luisa::compute::warp_is_first_active_lane()) {
                    emit_direct(sum);
                };
            } $else {
                if (mode >= 2u) {
                    emit_film_pair_reduced_lane(
                        index, [&](const UInt &safe_partner,
                                   const Bool &pair_match,
                                   const Bool &is_even) noexcept {
                            const auto partner_value =
                                luisa::compute::warp_read_lane(value, safe_partner);
                            $if(!pair_match | is_even) {
                                emit_direct(select(value, value + partner_value, pair_match));
                            };
                        });
                } else {
                    emit_direct(value);
                }
            };
        }
    };
}

void atomic_accumulate_light_pass(const BufferFloat4 &light_passes,
                                  const UInt &light_pass_base,
                                  LightPassBuffer pass,
                                  const Float3 &value) noexcept {
  with_light_storage(light_passes, [&] {
    atomic_accumulate_float3(light_passes,
                             light_pass_base + light_pass_index(pass), value);
  });
}

void atomic_accumulate_radiance(
    const BufferFloat4 &combined, const BufferFloat4 &volume_guiding_raw,
    const UInt &pixel, const UInt &volume_guiding_raw_base, bool volume_guiding,
    const UInt &path_flags, const UInt &path_visibility, const UInt &path_depth,
    const Float3 &contribution, Bool primary_volume_scatter_override) noexcept {
  atomic_accumulate_float3(combined, pixel, contribution);
  if (!volume_guiding) {
    return;
  }

  const auto primary_volume_direct =
      primary_volume_scatter_override & (path_depth == 0u);
  const auto primary_transmit =
      ((path_flags & integrators::transport::state::flag_volume_primary_transmit) != 0u) &
      !primary_volume_direct;
  const auto volume_scatter =
      !primary_transmit &
      (primary_volume_direct |
       ((path_visibility & integrators::transport::state::visibility_volume_scatter) !=
        0u));
  $if(primary_transmit) {
    atomic_accumulate_float3(volume_guiding_raw,
                             volume_guiding_raw_base +
                                 volumes::guiding::raw_transmit_slot,
                             contribution);
  };
  $if(volume_scatter) {
    atomic_accumulate_float3(volume_guiding_raw,
                             volume_guiding_raw_base +
                                 volumes::guiding::raw_scatter_slot,
                             contribution);
  };
}

namespace {

// Enumerate the ordered local contribution of one serial path sample. The
// per-sample specialization writes each already-clamped contribution directly
// when it is produced, avoiding a path-lifetime film staging record.
template<typename Emit>
void emit_path_sample_film_contributions(PathSampleContext &sample,
    Emit &&emit) noexcept {
    auto &invocation = sample.invocation;
  emit(invocation.combined_sum, invocation.combined, invocation.pixel,
       make_float4(sample.radiance, sample.sample_transparency));
  emit(invocation.normal_sum, invocation.normal, invocation.pixel,
         make_float4(sample.sample_normal, 1.0f));
  emit(invocation.albedo_sum, invocation.albedo, invocation.pixel,
         make_float4(sample.sample_albedo, 1.0f));
  if (invocation.config.diagnostic_aovs_enabled) {
    emit(invocation.diagnostic_geom_normal_sum, invocation.diagnostic_aovs,
         invocation.pixel * invocation.config.diagnostic_stride() + 0u,
         // W is reserved for unfiltered camera depth when requested.
         make_float4(sample.sample_geometric_normal,
                     invocation.config.camera_depth_pass ? 0.0f : 1.0f));
    emit(invocation.diagnostic_object_id_sum, invocation.diagnostic_aovs,
         invocation.pixel * invocation.config.diagnostic_stride() + 1u, sample.sample_object_id);
  }

  const auto emit_light_pass = [&](auto &sum, LightPassBuffer pass,
            const Float3 &value) noexcept {
    emit(sum, invocation.light_passes,
         invocation.light_pass_base + light_pass_index(pass),
                 make_float4(value, 1.0f));
        };
  emit_light_pass(invocation.diffuse_direct_sum,
        LightPassBuffer::diffuse_direct,
        sample.sample_diffuse_direct);
  emit_light_pass(invocation.diffuse_indirect_sum,
        LightPassBuffer::diffuse_indirect,
        sample.sample_diffuse_indirect);
  emit_light_pass(invocation.glossy_direct_sum, LightPassBuffer::glossy_direct,
        sample.sample_glossy_direct);
  emit_light_pass(invocation.glossy_indirect_sum,
        LightPassBuffer::glossy_indirect,
        sample.sample_glossy_indirect);
  emit_light_pass(invocation.transmission_direct_sum,
        LightPassBuffer::transmission_direct,
        sample.sample_transmission_direct);
  emit_light_pass(invocation.transmission_indirect_sum,
        LightPassBuffer::transmission_indirect,
        sample.sample_transmission_indirect);
  emit_light_pass(invocation.volume_direct_sum, LightPassBuffer::volume_direct,
        sample.sample_volume_direct);
  emit_light_pass(invocation.volume_indirect_sum,
        LightPassBuffer::volume_indirect,
        sample.sample_volume_indirect);
  emit_light_pass(invocation.emission_sum, LightPassBuffer::emission,
        sample.sample_emission);
  emit_light_pass(invocation.environment_sum, LightPassBuffer::environment,
        sample.sample_environment);
  emit_light_pass(invocation.glossy_color_sum, LightPassBuffer::glossy_color,
        sample.sample_glossy_color);
  emit_light_pass(invocation.transmission_color_sum,
        LightPassBuffer::transmission_color,
        sample.sample_transmission_color);

    if (invocation.config.volume_state) {
    const auto emit_volume_guiding = [&](auto &sum, std::uint32_t slot,
                const Float4 &value) noexcept {
      emit(sum, invocation.volume_guiding_raw,
           invocation.volume_guiding_raw_base + slot, value);
            };
    emit_volume_guiding(invocation.volume_guiding_scatter_sum,
            volumes::guiding::raw_scatter_slot,
                        make_float4(sample.volume_guiding_scatter, 0.0f));
    emit_volume_guiding(invocation.volume_guiding_transmit_sum,
            volumes::guiding::raw_transmit_slot,
                        make_float4(sample.volume_guiding_transmit, 0.0f));
        const auto primary_volume_transmit =
        (sample.path_flags & integrators::transport::state::flag_volume_primary_transmit) !=
        0u;
        emit_volume_guiding(
            invocation.volume_guiding_optical_depth_sum,
            volumes::guiding::optical_depth_slot,
        select(make_float4(0.0f),
               make_float4(sample.optical_depth, 1.0f, 0.0f, 0.0f),
                primary_volume_transmit));
    }
}

}// namespace

void PathSampleContext::accumulate_light_pass(LightPassBuffer pass,
    Float3 contribution) noexcept {
    auto &invocation = this->invocation;
  if (invocation.film_accumulation == PathFilmAccumulation::atomic) {
    atomic_accumulate_light_pass(invocation.light_passes,
                                 invocation.light_pass_base, pass,
            contribution);
        return;
    }
    switch (pass) {
        case LightPassBuffer::diffuse_direct:
            sample_diffuse_direct += contribution;
            break;
        case LightPassBuffer::diffuse_indirect:
            sample_diffuse_indirect += contribution;
            break;
        case LightPassBuffer::glossy_direct:
            sample_glossy_direct += contribution;
            break;
        case LightPassBuffer::glossy_indirect:
            sample_glossy_indirect += contribution;
            break;
        case LightPassBuffer::transmission_direct:
            sample_transmission_direct += contribution;
            break;
        case LightPassBuffer::transmission_indirect:
            sample_transmission_indirect += contribution;
            break;
        case LightPassBuffer::volume_direct:
            sample_volume_direct += contribution;
            break;
        case LightPassBuffer::volume_indirect:
            sample_volume_indirect += contribution;
            break;
        case LightPassBuffer::emission:
            sample_emission += contribution;
            break;
        case LightPassBuffer::environment:
            sample_environment += contribution;
            break;
        case LightPassBuffer::glossy_color:
            sample_glossy_color += contribution;
            break;
        case LightPassBuffer::transmission_color:
            sample_transmission_color += contribution;
            break;
    }
}

void PathSampleContext::accumulate_normal_pass(Float3 contribution) noexcept {
    auto &invocation = this->invocation;
  if (invocation.film_accumulation == PathFilmAccumulation::atomic) {
    with_pixel_pass_storage(invocation.normal, invocation.combined, [&] {
      atomic_accumulate_float3(invocation.normal, invocation.pixel, contribution);
    });
        return;
    }
    sample_normal += contribution;
}

void PathSampleContext::accumulate_albedo_pass(Float3 contribution) noexcept {
    auto &invocation = this->invocation;
  if (invocation.film_accumulation == PathFilmAccumulation::atomic) {
    with_pixel_pass_storage(invocation.albedo, invocation.combined, [&] {
      atomic_accumulate_float3(invocation.albedo, invocation.pixel, contribution);
    });
        return;
    }
    sample_albedo += contribution;
}

void PathSampleContext::accumulate_position_pass(Float3 position) noexcept {
    // The caller holds the same accepted-primary-hit predicate as the
    // shading normal. Misses stay zero and W counts the accepted samples.
    auto &invocation = this->invocation;
    const auto point = make_float4(position, 1.0f);
    if (invocation.film_accumulation == PathFilmAccumulation::atomic) {
        atomic_accumulate_float4(invocation.diagnostic_aovs,
                                 invocation.pixel * invocation.config.diagnostic_stride() + 2u,
                                 point);
    } else {
        *invocation.diagnostic_position_sum += point;
    }
}

void PathSampleContext::accumulate_diagnostic_aovs(
    Float3 geom_normal, Float4 object_id) noexcept {
    auto &invocation = this->invocation;
    if (!invocation.config.diagnostic_aovs_enabled) {
        return;
    }
    if (invocation.film_accumulation == PathFilmAccumulation::atomic) {
        atomic_accumulate_float3(
            invocation.diagnostic_aovs, invocation.pixel * invocation.config.diagnostic_stride() + 0u, geom_normal);
        atomic_accumulate_float4(
            invocation.diagnostic_aovs, invocation.pixel * invocation.config.diagnostic_stride() + 1u, object_id);
        return;
    }
    sample_geometric_normal += geom_normal;
    sample_object_id += object_id;
}

void PathSampleContext::accumulate_radiance(
    Float3 contribution, Bool primary_volume_scatter_override) noexcept {
    accumulate_radiance_at_state(std::move(contribution), path_flags,
                                 cycles_path_visibility, path_depth,
                                 std::move(primary_volume_scatter_override));
}

void PathSampleContext::accumulate_radiance_at_state(
    Float3 contribution, UInt event_path_flags, UInt event_path_visibility,
    UInt event_path_depth, Bool primary_volume_scatter_override) noexcept {
    auto &invocation = this->invocation;
    const auto atomic_film =
        invocation.film_accumulation == PathFilmAccumulation::atomic;
    if (atomic_film) {
        atomic_accumulate_radiance(
            invocation.combined, invocation.volume_guiding_raw,
            invocation.pixel, invocation.volume_guiding_raw_base,
            invocation.config.volume_state != nullptr, event_path_flags,
            event_path_visibility, event_path_depth, contribution,
            primary_volume_scatter_override);
        return;
    } else {
        radiance += contribution;
    }
    if (!invocation.config.volume_state) {
        return;
    }

    // This is the exact priority used by
    // film_write_volume_scattering_guiding_pass(): primary transmission wins
    // over volume-scatter visibility. A primary volume NEE shadow path is the
    // one exception; Cycles clears PRIMARY_TRANSMIT and injects VOLUME_SCATTER
    // into the copied shadow state before writing Combined.
    const auto primary_volume_direct =
        primary_volume_scatter_override & (event_path_depth == 0u);
    const auto primary_transmit =
        ((event_path_flags &
          integrators::transport::state::flag_volume_primary_transmit) != 0u) &
        !primary_volume_direct;
    const auto volume_scatter =
        !primary_transmit &
        (primary_volume_direct |
         ((event_path_visibility &
           integrators::transport::state::visibility_volume_scatter) != 0u));
    volume_guiding_transmit +=
        select(make_float3(0.0f), contribution, primary_transmit);
    volume_guiding_scatter +=
        select(make_float3(0.0f), contribution, volume_scatter);
}

void PathSampleContext::accumulate_transparency(Float transparency) noexcept {
    auto &invocation = this->invocation;
    const auto atomic_film =
      invocation.film_accumulation == PathFilmAccumulation::atomic;
    if (atomic_film) {
        $if(transparency != 0.0f) {
            const auto mode = film_atomic_warp_agg_mode();
            if (mode == 0u) {
                invocation.combined.atomic(invocation.pixel).w.fetch_add(transparency);
            } else {
                $if(luisa::compute::warp_active_all_equal(invocation.pixel)) {
                    const auto sum = luisa::compute::warp_active_sum(transparency);
                    $if(luisa::compute::warp_is_first_active_lane()) {
                        invocation.combined.atomic(invocation.pixel).w.fetch_add(sum);
                    };
                } $else {
                    if (mode >= 2u) {
                        emit_film_pair_reduced_lane(
                            invocation.pixel,
                            [&](const UInt &safe_partner, const Bool &pair_match,
                                const Bool &is_even) noexcept {
                                const auto partner_t =
                                    luisa::compute::warp_read_lane(transparency, safe_partner);
                                $if(!pair_match | is_even) {
                                    invocation.combined.atomic(invocation.pixel)
                                        .w.fetch_add(select(transparency, transparency + partner_t,
                                                            pair_match));
                                };
                            });
                    } else {
                        invocation.combined.atomic(invocation.pixel).w.fetch_add(transparency);
                    }
                };
            }
        };
    } else {
        sample_transparency += transparency;
    }
    if (!invocation.config.volume_state) {
        return;
    }
    const auto primary_transmit =
      (path_flags & integrators::transport::state::flag_volume_primary_transmit) != 0u;
    if (atomic_film) {
        $if(primary_transmit) {
      atomic_accumulate_float3(invocation.volume_guiding_raw,
                invocation.volume_guiding_raw_base +
                    volumes::guiding::raw_transmit_slot,
                make_float3(transparency));
        };
    } else {
        volume_guiding_transmit +=
        select(make_float3(0.0f), make_float3(transparency), primary_transmit);
    }
}

void accumulate_path_sample(PathSampleContext &sample) noexcept {
    auto &invocation = sample.invocation;

  if (invocation.film_accumulation == PathFilmAccumulation::atomic) {
        // Optical depth is path-terminal state in Cycles, not an additive
        // per-event film contribution. Keep this one scalar live and write it
        // exactly once when the path terminates.
        if (invocation.config.volume_state) {
            const auto primary_volume_transmit =
                (sample.path_flags &
           integrators::transport::state::flag_volume_primary_transmit) != 0u;
            $if(primary_volume_transmit) {
        atomic_accumulate_float4(
                    invocation.volume_guiding_raw,
                    invocation.volume_guiding_raw_base +
                        volumes::guiding::optical_depth_slot,
            make_float4(sample.optical_depth, 1.0f, 0.0f, 0.0f));
            };
        }
        const auto mode = film_atomic_warp_agg_mode();
        if (mode == 0u) {
            invocation.sample_count.atomic(invocation.pixel).fetch_add(1u);
        } else {
            $if(luisa::compute::warp_active_all_equal(invocation.pixel)) {
                const auto active_count =
                    luisa::compute::warp_active_count_bits(true);
                $if(luisa::compute::warp_is_first_active_lane()) {
                    invocation.sample_count.atomic(invocation.pixel)
                        .fetch_add(active_count);
                };
            } $else {
                if (mode >= 2u) {
                    emit_film_pair_reduced_lane(
                        invocation.pixel,
                        [&](const UInt &, const Bool &pair_match,
                            const Bool &is_even) noexcept {
                            $if(!pair_match | is_even) {
                                invocation.sample_count.atomic(invocation.pixel)
                                    .fetch_add(select(1u, 2u, pair_match));
                            };
                        });
                } else {
                    invocation.sample_count.atomic(invocation.pixel).fetch_add(1u);
                }
            };
        }
        return;
    }

    auto &radiance = sample.radiance;
  radiance = select(radiance, make_float3(0.0f),
        any(luisa::compute::dsl::isnan(radiance)));

    emit_path_sample_film_contributions(
      sample, [](auto &sum, const BufferFloat4 &, const UInt &,
                 const Float4 &value) noexcept { sum += value; });
    invocation.completed += 1u;
}

void PathKernelInvocation::write_film() noexcept {
    // Atomic per-sample film contributions are reduced at the end of the
    // sample itself, after its final suspension. There is no local film to
    // flush in this specialization.
    if (film_accumulation == PathFilmAccumulation::atomic) {
        return;
    }
    if (film_accumulation == PathFilmAccumulation::warp_reduce) {
        const auto reduce_f4 = [](const Float4 &v) noexcept {
            return luisa::compute::warp_active_sum(v);
        };
        const auto r_combined = reduce_f4(combined_sum);
        const auto r_normal = reduce_f4(normal_sum);
        const auto r_albedo = reduce_f4(albedo_sum);
        Float4 r_diag_gn = make_float4(0.0f);
        Float4 r_diag_oid = make_float4(0.0f);
        if (config.diagnostic_aovs_enabled) {
            r_diag_gn = reduce_f4(diagnostic_geom_normal_sum);
            r_diag_oid = reduce_f4(diagnostic_object_id_sum);
        }
        std::optional<Float4> r_position;
        if (config.camera_position_pass) {
            r_position.emplace(reduce_f4(*diagnostic_position_sum));
        }
        const auto r_diffuse_direct = reduce_f4(diffuse_direct_sum);
        const auto r_diffuse_indirect = reduce_f4(diffuse_indirect_sum);
        const auto r_glossy_direct = reduce_f4(glossy_direct_sum);
        const auto r_glossy_indirect = reduce_f4(glossy_indirect_sum);
        const auto r_transmission_direct = reduce_f4(transmission_direct_sum);
        const auto r_transmission_indirect = reduce_f4(transmission_indirect_sum);
        const auto r_volume_direct = reduce_f4(volume_direct_sum);
        const auto r_volume_indirect = reduce_f4(volume_indirect_sum);
        const auto r_emission = reduce_f4(emission_sum);
        const auto r_environment = reduce_f4(environment_sum);
        const auto r_glossy_color = reduce_f4(glossy_color_sum);
        const auto r_transmission_color = reduce_f4(transmission_color_sum);
        const auto r_completed = luisa::compute::warp_active_sum(completed);
        Float4 r_vg_scatter = make_float4(0.0f);
        Float4 r_vg_transmit = make_float4(0.0f);
        Float4 r_vg_optical = make_float4(0.0f);
        if (config.volume_state) {
            r_vg_scatter = reduce_f4(volume_guiding_scatter_sum);
            r_vg_transmit = reduce_f4(volume_guiding_transmit_sum);
            r_vg_optical = reduce_f4(volume_guiding_optical_depth_sum);
        }
        $if((luisa::compute::dispatch_x() & 7u) == 0u) {
            const auto add_float4 = [](const BufferFloat4 &buffer,
                                       const UInt &index,
                                       const Float4 &value) noexcept {
                buffer.write(index, buffer.read(index) + value);
            };
            add_float4(combined, pixel, r_combined);
            add_float4(normal, pixel, r_normal);
            add_float4(albedo, pixel, r_albedo);
            if (config.diagnostic_aovs_enabled) {
                add_float4(diagnostic_aovs, pixel * config.diagnostic_stride() + 0u, r_diag_gn);
                add_float4(diagnostic_aovs, pixel * config.diagnostic_stride() + 1u, r_diag_oid);
                if (config.camera_position_pass) {
                    add_float4(diagnostic_aovs, pixel * config.diagnostic_stride() + 2u, *r_position);
                }
            }
            add_float4(light_passes,
                       light_pass_base +
                           light_pass_index(LightPassBuffer::diffuse_direct),
                       r_diffuse_direct);
            add_float4(light_passes,
                       light_pass_base +
                           light_pass_index(LightPassBuffer::diffuse_indirect),
                       r_diffuse_indirect);
            add_float4(light_passes,
                       light_pass_base +
                           light_pass_index(LightPassBuffer::glossy_direct),
                       r_glossy_direct);
            add_float4(light_passes,
                       light_pass_base +
                           light_pass_index(LightPassBuffer::glossy_indirect),
                       r_glossy_indirect);
            add_float4(light_passes,
                       light_pass_base +
                           light_pass_index(LightPassBuffer::transmission_direct),
                       r_transmission_direct);
            add_float4(light_passes,
                       light_pass_base +
                           light_pass_index(LightPassBuffer::transmission_indirect),
                       r_transmission_indirect);
            add_float4(light_passes,
                       light_pass_base +
                           light_pass_index(LightPassBuffer::volume_direct),
                       r_volume_direct);
            add_float4(light_passes,
                       light_pass_base +
                           light_pass_index(LightPassBuffer::volume_indirect),
                       r_volume_indirect);
            add_float4(light_passes,
                       light_pass_base + light_pass_index(LightPassBuffer::emission),
                       r_emission);
            add_float4(light_passes,
                       light_pass_base +
                           light_pass_index(LightPassBuffer::environment),
                       r_environment);
            add_float4(light_passes,
                       light_pass_base +
                           light_pass_index(LightPassBuffer::glossy_color),
                       r_glossy_color);
            add_float4(light_passes,
                       light_pass_base +
                           light_pass_index(LightPassBuffer::transmission_color),
                       r_transmission_color);
            if (config.volume_state) {
                add_float4(volume_guiding_raw,
                           volume_guiding_raw_base +
                               volumes::guiding::raw_scatter_slot,
                           r_vg_scatter);
                add_float4(volume_guiding_raw,
                           volume_guiding_raw_base +
                               volumes::guiding::raw_transmit_slot,
                           r_vg_transmit);
                add_float4(volume_guiding_raw,
                           volume_guiding_raw_base +
                               volumes::guiding::optical_depth_slot,
                           r_vg_optical);
            }
            sample_count.write(pixel, sample_count.read(pixel) + r_completed);
        };
        return;
    }
  const auto write_float4 = [](const BufferFloat4 &buffer, const UInt &index,
                                  const Float4 &value) noexcept {
        buffer.write(index, value);
    };

    write_float4(combined, pixel, combined_sum);
    write_float4(normal, pixel, normal_sum);
    write_float4(albedo, pixel, albedo_sum);
    if (config.diagnostic_aovs_enabled) {
        write_float4(diagnostic_aovs, pixel * config.diagnostic_stride() + 0u,
                     diagnostic_geom_normal_sum);
        write_float4(diagnostic_aovs, pixel * config.diagnostic_stride() + 1u,
                     diagnostic_object_id_sum);
        if (config.camera_position_pass) {
            write_float4(diagnostic_aovs, pixel * config.diagnostic_stride() + 2u,
                         *diagnostic_position_sum);
        }
    }
  write_float4(light_passes,
        light_pass_base +
            light_pass_index(LightPassBuffer::diffuse_direct),
        diffuse_direct_sum);
  write_float4(light_passes,
        light_pass_base +
            light_pass_index(LightPassBuffer::diffuse_indirect),
        diffuse_indirect_sum);
  write_float4(light_passes,
        light_pass_base +
            light_pass_index(LightPassBuffer::glossy_direct),
        glossy_direct_sum);
  write_float4(light_passes,
        light_pass_base +
            light_pass_index(LightPassBuffer::glossy_indirect),
        glossy_indirect_sum);
  write_float4(light_passes,
        light_pass_base +
            light_pass_index(LightPassBuffer::transmission_direct),
        transmission_direct_sum);
  write_float4(light_passes,
        light_pass_base +
            light_pass_index(LightPassBuffer::transmission_indirect),
        transmission_indirect_sum);
  write_float4(light_passes,
        light_pass_base +
            light_pass_index(LightPassBuffer::volume_direct),
        volume_direct_sum);
  write_float4(light_passes,
        light_pass_base +
            light_pass_index(LightPassBuffer::volume_indirect),
        volume_indirect_sum);
  write_float4(light_passes,
               light_pass_base + light_pass_index(LightPassBuffer::emission),
        emission_sum);
  write_float4(light_passes,
               light_pass_base + light_pass_index(LightPassBuffer::environment),
        environment_sum);
  write_float4(light_passes,
        light_pass_base +
            light_pass_index(LightPassBuffer::glossy_color),
        glossy_color_sum);
  write_float4(light_passes,
        light_pass_base +
            light_pass_index(LightPassBuffer::transmission_color),
        transmission_color_sum);

    if (config.volume_state) {
    write_float4(volume_guiding_raw,
                 volume_guiding_raw_base + volumes::guiding::raw_scatter_slot,
            volume_guiding_scatter_sum);
    write_float4(volume_guiding_raw,
                 volume_guiding_raw_base + volumes::guiding::raw_transmit_slot,
            volume_guiding_transmit_sum);
    write_float4(volume_guiding_raw,
                 volume_guiding_raw_base + volumes::guiding::optical_depth_slot,
            volume_guiding_optical_depth_sum);
    }
    sample_count.write(pixel, completed);
}

}// namespace psycles::render::detail
