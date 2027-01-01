#include "shadow.h"
#include "edge.h"
#include <psycles/render/integrators/transport/volume/homogeneous/transport.h>

#include "boundary.h"
#include "../manifold/walk.h"
#include "majorant/provider.h"
#include "random.h"
#include "path_shader.h"

#include <psycles/render/path_flags.h>
#include <psycles/core/device/lookup3.h>
#include <psycles/render/integrators/transport/state.h>
#include <psycles/render/samplers/address.h>
#include <psycles/render/integrators/transport/volume/heterogeneous/collision.h>
#include <psycles/render/integrators/transport/volume/heterogeneous/shadow.h>
#include <psycles/render/integrators/transport/surface/ray.h>
#include <psycles/render/integrators/transport/volume/majorant/overlap.h>
#include <psycles/render/integrators/transport/volume/shadow_interval.h>

#include <algorithm>
#include <cstdlib>
#include <optional>
#include <type_traits>
#include <utility>

namespace psycles::render::detail {
namespace {

struct EdgeInput {
    struct Invocation {
        struct { const std::shared_ptr<const SamplerInstance> &sampler; } config;
        const Var<RenderKernelParameters> &parameters;
    } invocation;
    const shaders::PathState &state;
    const UInt &visibility;
    const UInt &rng_hash;
    const UInt &path_rng_offset;
    const UInt &sample_index;
    Float3 *emission;
    bool shadow;
};

class VolumeShadowComponentImpl final
    : public VolumeShadowComponent, public EdgeMedium {

  private:
    std::shared_ptr<SceneData> _scene;
    std::shared_ptr<const VolumeMajorantRuntime> _majorants;
    std::size_t _stack_size;
    std::shared_ptr<const SamplerInstance> _sampler;
    std::uint32_t _max_volume_shadow_steps;
    std::shared_ptr<
        const TriangleVolumeBoundaryComponent>
        _boundary;
    std::unique_ptr<
        HeterogeneousVolumeShadowComponent>
        _heterogeneous;

    [[nodiscard]] Bool _stack_is_heterogeneous(
        const VolumeStack &stack)
        const noexcept {
        return stack.any(
            [this](const VolumeStackEntry &entry) noexcept {
                return !volume_is_homogeneous(_scene, entry);
            });
    }

    [[nodiscard]] static bool _may_have_heterogeneous_volume(
        const std::shared_ptr<SceneData> &scene,
        const std::shared_ptr<const VolumeMajorantRuntime> &majorants) noexcept {
        if (!majorants || majorants->node_count == 0u ||
            majorants->root_count == 0u || majorants->range_count == 0u ||
            majorants->world_range >= majorants->range_count) {
            return false;
        }
        if (scene && scene->shader_runtime) {
            constexpr auto het_mask = static_cast<unsigned>(
                compiler::svm::SD_HETEROGENEOUS_VOLUME |
                compiler::svm::SD_NEED_VOLUME_ATTRIBUTES);
            for (const auto &ks : scene->shader_runtime->compilation.kernel_shaders) {
                if ((static_cast<unsigned>(ks.flags) & het_mask) != 0u) {
                    return true;
                }
            }
            return false;
        }
        return true;
    }

  public:
    explicit VolumeShadowComponentImpl(
        const PathKernelConfig &config)
        : _scene{config.scene}, _majorants{config.volume_majorants},
          _stack_size{
              std::max(
                  std::size_t{
                      config.volume_stack_size},
                  std::size_t{1u})},
          _sampler{config.sampler}, _max_volume_shadow_steps{std::max(
              config.tuning.volume_shadow_max_steps.value_or(
                  config.max_volume_shadow_steps),
              1u)},
          _boundary{
              make_triangle_volume_boundary_component()},
          _heterogeneous{
              _may_have_heterogeneous_volume(config.scene, config.volume_majorants)
                  ? make_heterogeneous_volume_shadow_component()
                  : nullptr} {}

    template <bool Spectral, typename Input>
    [[nodiscard]] auto _emit_impl(
        const Input &sample,
        const VolumeStack &path_stack,
        Var<luisa::compute::Ray> shadow_ray,
        UInt light_instance,
        UInt light_primitive,
        const SurfaceVolumeShadowSource *source = nullptr,
        VolumeStack *end_stack = nullptr) const noexcept {
        constexpr auto path_edge = std::is_same_v<Input, EdgeInput>;
        const auto visibility = [&] {
            if constexpr (path_edge) { return sample.visibility; }
            else { return shadow_visibility; }
        }();
        using ColorT = std::conditional_t<Spectral, Float4, Float3>;
        const auto make_color = [](float s) noexcept -> ColorT {
            if constexpr (Spectral) {
                return make_float4(s);
            } else {
                return make_float3(s);
            }
        };
        VolumeStack shadow_stack{_stack_size};
        shadow_stack.copy_from(path_stack);
        const auto ray_origin = shadow_ray->origin();
        const auto ray_direction = shadow_ray->direction();
        if (source && _scene->volume_metadata.outgoing_medium) {
            shadow_stack.assign_medium(
                source->entry, source->surface_has_volume,
                source->crosses_or_into_medium);
        } else if (source) {
            // The geometric normal is oriented towards the incoming ray.
            // Only transmission crosses the boundary at the shading point.
            shadow_stack.cross_boundary(
                source->entry, source->back_facing,
                source->surface_has_volume,
                source->crosses_or_into_medium);
        }
        VolumeShadowIntervalCursor interval{shadow_ray->t_min()};
        UInt shadow_rng_offset = sample.path_rng_offset;
        ColorT transmittance = make_color(1.0f);
        Bool active = true;
        VolumeShadowHitHistory history;
        UInt step_count = 0u;
        const bool audit = _scene->volume_shadow_guard_hits &&
                           _scene->volume_shadow_guard_hits->size() > 1u;
        std::optional<Float> previous_t, hit_t;
        if (audit) {
            previous_t.emplace(0.0f);
            hit_t.emplace(0.0f);
        }

        const bool use_volume_boundary_accel =
            _scene->volume_boundary_accel.has_value() &&
            _scene->primary_to_volume_local_buffer.has_value();
        UInt local_light_inst = surface_ray::invalid_primitive;
        if (use_volume_boundary_accel) {
            const auto n_primary = static_cast<std::uint32_t>(
                _scene->primary_to_volume_local_host.size());
            $if(light_instance < n_primary) {
                local_light_inst =
                    Expr<Buffer<luisa::uint>>{
                        *_scene->primary_to_volume_local_buffer}
                        .read(light_instance);
            };
        }

        $while(active & (step_count < _max_volume_shadow_steps)) {
            const auto committed = [&]() noexcept {
                const auto accept_surface = [&](auto &candidate) noexcept {
                    const auto hit = candidate.hit();
                    const auto &emitter = use_volume_boundary_accel ? local_light_inst : light_instance;
                    auto accept = !history.contains(hit->inst, hit->prim) &
                                  !surface_ray::same_primitive(hit->inst, hit->prim,
                                                               emitter, light_primitive);
                    if (use_volume_boundary_accel &&
                        !_scene->all_volume_boundary_primitives_have_volume) {
                        const auto primary =
                            (*_scene->volume_boundary_accel)->instance_user_id(hit->inst);
                        accept = accept & _boundary->has_volume(_scene, primary, hit->prim);
                    }
                    $if(accept) { candidate.commit(); };
                };
                if (use_volume_boundary_accel) {
                    return (*_scene->volume_boundary_accel)
                        ->traverse(shadow_ray, {.visibility_mask = visibility})
                        .on_surface_candidate(accept_surface)
                        .trace();
                }
                return _scene->accel
                    ->traverse(shadow_ray, {.visibility_mask = visibility})
                    .on_surface_candidate(accept_surface)
                    .on_procedural_candidate([](auto &) noexcept {})
                    .trace();
            }();
            Float segment_end = shadow_ray->t_max();
            $if(!committed->miss()) {
                segment_end = committed->committed_ray_t;
            };
            const auto segment_length =
                max(segment_end - interval.minimum(), 0.0f);
            $if((!shadow_stack.empty()) & (segment_length > 0.0f)) {
                const auto shader_state = [&] {
                    if constexpr (path_edge) { return sample.state; }
                    else {
                        return shaders::PathState{
                            shaders::path_ray_visibility_shadow, 0u,
                            sample.path_depth, sample.transparent_depth, sample.diffuse_depth,
                            sample.glossy_depth, sample.transmission_depth, sample.portal_depth};
                    }
                }();
                const PathVolumeShader volume_shader{
                    _scene, sample.invocation.parameters, ray_origin, ray_direction,
                    interval.minimum(), 0.5f, shadow_stack.entry(0u).object, shader_state,
                    core::device::lookup3::hash(sample.rng_hash ^ 0xd9111870u,
                                             shadow_rng_offset, sample.sample_index),
                    [&] {
                        if constexpr (path_edge) { return sample.shadow; }
                        return true;
                    }(), false,
                    [&]() -> const SpectrumInstance * {
                        if constexpr (Spectral) { return &sample.spectrum(); }
                        return nullptr;
                    }(),
                    [&]() -> std::optional<SampledWavelengths> {
                        if constexpr (Spectral) { return sample.sampled_wavelengths(); }
                        return std::nullopt;
                    }()};
                const auto apply_homogeneous_transmittance = [&]() noexcept {
                    const auto coefficients = volume_shader.evaluate(
                        shadow_stack, ray_origin + ray_direction * interval.minimum());
                    if constexpr (path_edge) {
                        if (sample.emission) {
                            *sample.emission += transmittance *
                                HomogeneousVolumeTransport{}.emission_integral(coefficients, segment_length);
                        }
                    }
                    const auto sigma_t = [&]() noexcept -> ColorT {
                        if constexpr (Spectral) {
                            return coefficients.spectral_sigma_t.has_value()
                                       ? coefficients.spectral_sigma_t->chunk_at(
                                             0u)
                                       : make_float4(coefficients.sigma_t, 0.0f);
                        } else {
                            return coefficients.sigma_t;
                        }
                    }();
                    const auto active_extinction = sigma_t > 0.0f;
                    const auto safe_sigma_t =
                        select(make_color(0.0f), sigma_t, active_extinction);
                    const auto clamped_optical_depth =
                        min(safe_sigma_t * segment_length, make_color(105.0f));
                    transmittance *= select(
                        make_color(1.0f), exp(-clamped_optical_depth),
                        active_extinction);
                };
                if (_heterogeneous) {
                    const auto heterogeneous = _stack_is_heterogeneous(shadow_stack);
                    $if(heterogeneous) {
                        const auto tracking_rng_offset =
                            samplers::scramble_path_offset(
                                shadow_rng_offset,
                                heterogeneous_shadow_scramble_seed);
                        PathVolumeTrackingRandomSource random{
                            *sample.invocation.config.sampler,
                            sample.sample_index,
                            sample.rng_hash};
                        auto majorant_provider =
                            make_scene_volume_majorant_entry_provider(volume_shader);
                        const auto interval_to = [&](const Float &end, const UInt &offset) {
                            Expr<Buffer<VolumeMajorantNodeGpu>> nodes{
                                _majorants->node_buffer};
                            Expr<Buffer<VolumeMajorantRootGpu>> roots{
                                _majorants->root_buffer};
                            Expr<Buffer<VolumeMajorantRootRangeGpu>> ranges{
                                _majorants->range_buffer};
                            return VolumeMajorantOverlapTraversal{
                                std::move(nodes),
                                std::move(roots),
                                std::move(ranges),
                                _majorants->node_count,
                                _majorants->root_count,
                                _majorants->range_count,
                                _majorants->world_range,
                                shadow_stack,
                                *majorant_provider,
                                ray_origin,
                                ray_direction,
                                interval.minimum(),
                                end,
                                random.shade_offset(offset)};
                        };
                        auto traversal = interval_to(segment_end, tracking_rng_offset);
                        auto collisions =
                            make_stacked_heterogeneous_volume_collision_provider(
                                volume_shader,
                                shadow_stack,
                                ray_origin,
                                ray_direction, _majorants->all_extinction_bounds);
                        if constexpr (Spectral) {
                            const auto sec_term =
                                sample.spectrum().dimension() == 1u
                                    ? Bool{true}
                                    : (sample.is_xyz3()
                                           ? Bool{false}
                                           : sample
                                                 .spectral_secondary_terminated());
                            const auto estimate = _heterogeneous->emit_spectral(
                                traversal,
                                random,
                                *collisions,
                                transmittance,
                                tracking_rng_offset,
                                sec_term);
                            transmittance = estimate.throughput;
                        } else {
                            if constexpr (path_edge) {
                                if (sample.emission) {
                                    // Estimate the source integral independently of the
                                    // extinction walk. An emissive interval can have zero
                                    // extinction (and thus zero collision candidates).
                                    const auto source_offset = samplers::scramble_path_offset(
                                        shadow_rng_offset, heterogeneous_emission_scramble_seed);
                                    const auto prefix_offset = samplers::scramble_path_offset(
                                        shadow_rng_offset, heterogeneous_prefix_scramble_seed);
                                    const auto u = random.scatter_distance(source_offset);
                                    Float t = u * segment_length;
                                    Float inv_pdf = segment_length;
                                    $if(segment_end >= 1.e30f) {
                                        // Invert t/(1+t) on an unbounded world ray.
                                        const Float w = 1.f / max(1.f - u, 0x1p-24f);
                                        t = u * w;
                                        inv_pdf = w * w;
                                    };
                                    t += interval.minimum();
                                    const auto source = collisions->evaluate(t, true, nullptr);
                                    $if(source.has_emission) {
                                        auto prefix = interval_to(t, prefix_offset);
                                        const auto estimate = _heterogeneous->emit(
                                            prefix, random, *collisions, transmittance, prefix_offset);
                                        *sample.emission +=
                                            estimate.throughput * source.emission * inv_pdf;
                                    };
                                }
                            }
                            const auto estimate = _heterogeneous->emit(
                                traversal,
                                random,
                                *collisions,
                                transmittance,
                                tracking_rng_offset);
                            transmittance = estimate.throughput;
                        }
                    }
                    $else {
                        apply_homogeneous_transmittance();
                    };
                } else {
                    apply_homogeneous_transmittance();
                }
            };

            $if(committed->miss()) {
                active = false;
            }
            $else {
                const auto resolved_inst =
                    use_volume_boundary_accel
                        ? (*_scene->volume_boundary_accel)
                              ->instance_user_id(committed->inst)
                        : committed->inst;
                const auto boundary = _boundary->resolve(
                    _scene, resolved_inst, committed->prim, ray_direction);
                if (_scene->volume_metadata.outgoing_medium) {
                    shadow_stack.assign_medium(
                        boundary.primitive.volume_stack_entry(),
                        boundary.primitive.material.has_volume, !boundary.back_facing);
                } else {
                    shadow_stack.cross_boundary(
                        boundary.primitive.volume_stack_entry(),
                        boundary.back_facing,
                        boundary.primitive.material.has_volume,
                        true);
                }
                cross_coincident_volume_boundaries(
                    _scene, shadow_stack, shadow_ray, visibility,
                    resolved_inst, committed->committed_ray_t);
                if (audit) {
                    *previous_t = *hit_t;
                    *hit_t = committed->committed_ray_t;
                }
                history.observe(committed->inst, committed->prim);
                const auto advanced_t = interval.advance(
                    max(shadow_ray->t_min(), committed->committed_ray_t));
                shadow_ray->set_t_min(advanced_t);
                step_count += 1u;
                $if(advanced_t >= shadow_ray->t_max()) {
                    active = false;
                };
                shadow_rng_offset += integrators::transport::state::bounce_dimension_count;
            };
        };
        $if(active) {
            if (_scene && _scene->volume_shadow_guard_hits) {
                const auto log = Expr<Buffer<luisa::uint>>{*_scene->volume_shadow_guard_hits};
                const auto old = log.atomic(0u).fetch_add(1u);
                if (audit) {
                    $if(old == 0u) {
                        const auto put = [&](unsigned i, Expr<float> t) {
                            log.write(i, luisa::compute::as<luisa::uint>(t));
                        };
                        log.write(1u, step_count);
                        log.write(2u, _max_volume_shadow_steps);
                        log.write(3u, history.instances.x);
                        log.write(4u, history.primitives.x);
                        log.write(5u, history.instances.y);
                        log.write(6u, history.primitives.y);
                        put(7u, *previous_t);
                        put(8u, *hit_t);
                        put(9u, shadow_ray->t_min());
                        put(10u, shadow_ray->t_max());
                        put(11u, ray_origin.x);
                        put(12u, ray_origin.y);
                        put(13u, ray_origin.z);
                        put(14u, ray_direction.x);
                        put(15u, ray_direction.y);
                        put(16u, ray_direction.z);
                        log.write(17u, use_volume_boundary_accel ? 1u : 0u);
                    };
                }
            }
        };
        if (end_stack) { end_stack->copy_from(shadow_stack); }
        return transmittance;
    }

    [[nodiscard]] std::size_t stack_size() const noexcept override { return _stack_size; }

    MediumTransfer evaluate(MediumTrack &track,
                            const Var<RenderKernelParameters> &parameters,
                            Var<luisa::compute::Ray> ray, const shaders::PathState &state,
                            UInt visibility, UInt source, UInt primitive,
                            UInt hash, UInt offset, UInt sample_index,
                            bool collect_emission, bool shadow) const noexcept override {
        MediumTransfer result;
        auto &stack = track.stack;
        $if(!track.initialized | (source == surface_ray::invalid_primitive)) {
            const auto probe = make_camera_volume_stack_component();
            (void)probe->initialize(_scene, ray->origin(), visibility, stack);
            track.initialized = true;
        };
        // The outgoing side determines membership even if the exact last
        // intersection lies at t_max or the offset rounded to the same point.
        // Entering an existing pair and leaving an absent pair are idempotent.
        if (_scene->primary_to_volume_local_buffer) {
            $if(source < static_cast<unsigned>(_scene->primary_to_volume_local_host.size())) {
                $if((*_scene->primary_to_volume_local_buffer)->read(source) !=
                    surface_ray::invalid_primitive) {
                    const auto b = _boundary->resolve(_scene, source, primitive, ray->direction());
                    if (_scene->volume_metadata.outgoing_medium) {
                        stack.assign_medium(b.primitive.volume_stack_entry(),
                                            b.primitive.material.has_volume, !b.back_facing);
                    } else {
                        stack.cross_boundary(b.primitive.volume_stack_entry(), b.back_facing,
                                             b.primitive.material.has_volume, true);
                    }
                };
            };
        }
        const EdgeInput input{{{_sampler}, parameters}, state, visibility, hash, offset, sample_index,
                              collect_emission ? &result.emission : nullptr, shadow};
        result.transmittance = _emit_impl<false>(
            input, stack, std::move(ray), source, primitive, nullptr, &stack);
        return result;
    }

    Float3 emit(
        const PathSampleContext &sample,
        const VolumeStack &path_stack,
        Var<luisa::compute::Ray> shadow_ray,
        UInt light_instance,
        UInt light_primitive) const noexcept override {
        return _emit_impl<false>(
            sample, path_stack, std::move(shadow_ray),
            std::move(light_instance), std::move(light_primitive));
    }

    Float4 emit_spectral(
        const PathSampleContext &sample,
        const VolumeStack &path_stack,
        Var<luisa::compute::Ray> shadow_ray,
        UInt light_instance,
        UInt light_primitive) const noexcept override {
        return _emit_impl<true>(
            sample, path_stack, std::move(shadow_ray),
            std::move(light_instance), std::move(light_primitive));
    }
};

}// namespace

std::shared_ptr<const EdgeMedium> make_edge_medium(const PathKernelConfig &config) {
    if (!config.volume_state) { return nullptr; }
    return std::make_shared<VolumeShadowComponentImpl>(config);
}

UInt2 photon_medium_key(const SceneData &scene, const VolumeStack &stack) noexcept {
    // A gather must not merge across a nested medium merely because the
    // two points share an outer boundary. Local indices are dense and
    // independent of the eye/light order of entry. Bit 63 is the world.
    UInt2 key = make_uint2(0u);
    const auto compact = scene.volume_boundary_accel &&
                         scene.primary_to_volume_local_buffer &&
                         scene.volume_boundary_accel->size() <= 63u;
    $for(i, stack.count()) {
        const auto entry = stack.entry(i);
        if (compact) {
            UInt index = 63u;
            $if(entry.instance_id < unsigned(scene.primary_to_volume_local_host.size())) {
                index = min(63u, (*scene.primary_to_volume_local_buffer)->read(entry.instance_id));
            };
            const auto bit = UInt{1u} << (index & 31u);
            key |= select(make_uint2(bit, 0u), make_uint2(0u, bit), index >= 32u);
        } else {
            // No limit on the number of volumes. Use both words of an
            // order-independent fingerprint, including per-instance identity.
            key += make_uint2(core::device::lookup3::hash(entry.object, entry.shader, entry.instance_id),
                              core::device::lookup3::hash(entry.instance_id, entry.object, entry.shader ^ 0x36c1839du));
        }
    };
    return select(key, make_uint2(1u, 0u), !stack.empty() & all(key == make_uint2(0u)));
}

SampledSpectrum photon_volume_transmittance(
    const PathKernelConfig &config, const Var<CausticTaskCall> &task,
    const Var<RenderKernelParameters> &parameters, Var<luisa::compute::Ray> ray,
    UInt source_instance, UInt source_primitive, UInt segment,
    UInt2 *medium, VolumeStack *forward_stack) noexcept {
    struct Invocation {
        const PathKernelConfig &config;
        const Var<RenderKernelParameters> &parameters;
    };
    struct ShadowInput {
        Invocation invocation;
        UInt path_depth, transparent_depth, diffuse_depth, glossy_depth, transmission_depth, portal_depth;
        UInt rng_hash, path_rng_offset, sample_index;
        Float u_lambda;
        UInt path_flags;
        const SpectrumInstance &spectrum() const { return *invocation.config.spectrum; }
        bool is_xyz3() const { return spectrum().is_xyz3(); }
        Bool spectral_secondary_terminated() const {
            return (path_flags & path_flag::spectral_collapsed) != 0u;
        }
        std::optional<SampledWavelengths> sampled_wavelengths() const {
            return spectrum().reconstruct_wavelengths_from_u(u_lambda, path_flags);
        }
    };
    ShadowInput input{{config, parameters}, task.path_depth, task.transparent_depth,
                      task.diffuse_depth, task.glossy_depth, task.transmission_depth,
                      task.portal_depth, core::device::lookup3::hash(
                          task.rng_hash, segment, 0x809140c7u),
                      task.rng_offset, task.sample_index, task.u_lambda, task.path_flags};
    const VolumeShadowComponentImpl traversal{config};
    std::optional<VolumeStack> enclosure;
    if (!forward_stack) {
        enclosure.emplace(std::max<std::size_t>(1u, config.volume_stack_size));
        const auto initial = make_camera_volume_stack_component();
        (void)initial->initialize(config.scene, ray->origin(), shadow_visibility, *enclosure);
    }
    auto &stack = forward_stack ? *forward_stack : *enclosure;
    auto transfer = [&]() noexcept {
        if (config.is_spectral()) {
            return reconstruct_caustic_canon_from_task4(
                config.spectrum->dimension(), traversal._emit_impl<true>(
                    input, stack, std::move(ray), source_instance, source_primitive,
                    nullptr, forward_stack));
        }
        return SampledSpectrum::from_vec3(traversal._emit_impl<false>(
            input, stack, std::move(ray), source_instance, source_primitive,
            nullptr, forward_stack));
    }();
    if (medium) { *medium = photon_medium_key(*config.scene, stack); }
    return transfer;
}

SurfaceVolumeShadowSource make_surface_volume_shadow_source(
    const SurfaceGeometryContext &surface,
    Expr<luisa::float3> shadow_direction) noexcept {
    const auto &scene = surface.bounce.sample.invocation.config.scene;
    const auto c = dot(surface.geometric_normal, shadow_direction);
    const Bool crosses_or_into =
        (scene && scene->volume_metadata.outgoing_medium)
            ? select(c <= 0.0f, c >= 0.0f, surface.point.back_facing)
            : (c < 0.0f);
    return SurfaceVolumeShadowSource{
        .entry = surface.volume_stack_entry,
        .back_facing = surface.point.back_facing,
        .surface_has_volume = surface.surface_has_volume,
        .crosses_or_into_medium = crosses_or_into,
        .source_hit_inst = surface.bounce.hit->inst,
        .source_hit_prim = surface.bounce.hit->prim};
}

SampledSpectrum surface_volume_transmittance(
    const SurfaceGeometryContext &surface,
    Var<luisa::compute::Ray> shadow_ray) noexcept {
    const auto &sample = surface.bounce.sample;
    const VolumeShadowComponentImpl traversal{sample.invocation.config};
    const auto src = make_surface_volume_shadow_source(surface, shadow_ray->direction());
    // Exclude the source triangle in acceleration-structure space. The
    // emitter is the finite endpoint, with no medium interval beyond it.
    if (sample.is_spectral()) {
        return sample.spectrum_canon_from_chunk0(
            traversal._emit_impl<true>(sample, *sample.volume.stack,
                                       std::move(shadow_ray), src.source_hit_inst,
                                       src.source_hit_prim, &src));
    }
    return SampledSpectrum::from_vec3(
        traversal._emit_impl<false>(sample, *sample.volume.stack,
                                    std::move(shadow_ray), src.source_hit_inst,
                                    src.source_hit_prim, &src));
}

SampledSpectrum deferred_surface_volume_transmittance(
    const PathSampleContext &sample,
    const Var<DirectLightTaskCall> &task,
    const DirectLightSpectrumExtension *spectral,
    const SurfaceVolumeShadowSource &source,
    UInt pre_scatter_path_flags,
    Var<luisa::compute::Ray> shadow_ray) noexcept {
    struct Invocation {
        const PathKernelConfig &config;
        const Var<RenderKernelParameters> &parameters;
    };
    struct TaskShadowInput {
        Invocation invocation;
        UInt path_depth, transparent_depth, diffuse_depth, glossy_depth, transmission_depth, portal_depth;
        UInt rng_hash, path_rng_offset, sample_index;
        Float u_lambda;
        UInt path_flags;
        const SpectrumInstance &spectrum() const { return *invocation.config.spectrum; }
        bool is_xyz3() const { return spectrum().is_xyz3(); }
        Bool spectral_secondary_terminated() const {
            return (path_flags & path_flag::spectral_collapsed) != 0u;
        }
        std::optional<SampledWavelengths> sampled_wavelengths() const {
            return spectrum().reconstruct_wavelengths_from_u(u_lambda, path_flags);
        }
    };
    const Float u_lambda =
        spectral != nullptr ? spectral->u_lambda : Float{0.0f};
    TaskShadowInput input{
        {sample.invocation.config, sample.invocation.parameters},
        task.path_depth,
        task.transparent_depth.cast<std::uint32_t>(),
        task.diffuse_depth.cast<std::uint32_t>(),
        task.glossy_depth.cast<std::uint32_t>(),
        task.transmission_depth,
        task.portal_depth.cast<std::uint32_t>(),
        task.rng_hash,
        task.rng_offset,
        task.sample_index,
        u_lambda,
        pre_scatter_path_flags};
    const VolumeShadowComponentImpl traversal{sample.invocation.config};
    if (sample.is_spectral()) {
        return sample.spectrum_canon_from_chunk0(
            traversal._emit_impl<true>(input, *sample.volume.stack,
                                       std::move(shadow_ray), source.source_hit_inst,
                                       source.source_hit_prim, &source));
    }
    return SampledSpectrum::from_vec3(
        traversal._emit_impl<false>(input, *sample.volume.stack,
                                    std::move(shadow_ray), source.source_hit_inst,
                                    source.source_hit_prim, &source));
}

std::unique_ptr<
    VolumeShadowComponent>
make_volume_shadow_component(
    const PathKernelConfig &config) {
    return std::make_unique<
        VolumeShadowComponentImpl>(
        config);
}

}// namespace psycles::render::detail
