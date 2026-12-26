/* SPDX-FileCopyrightText: 2011-2023 Blender Authors
 * SPDX-License-Identifier: Apache-2.0 */

#include "scatter.h"
#include <psycles/render/path_flags.h>
#include <psycles/render/integrators/transport/trace_schema.h>
#include <psycles/platform/device_execution.h>
#include "../manifold/task.h"
#include "../volume/boundary.h"
#include "ray_portal.h"
#include "mixture.h"
#include "lobes/scattering.h"

#include <cstdlib>
#include <string_view>

#include <luisa/dsl/sugar.h>

#include <psycles/render/shaders/closures/closure.h>
#include <psycles/render/integrators/transport/ray_differential.h>

namespace psycles::render::detail {
namespace trace_schema = integrators::transport::trace;
namespace {

// Volume shadows can run a second traversal between the surface hit
// and the continuation. Resolve its self-exclusion identity at the point
// of use from the same compact table as intersection, without carrying
// the shading object's index across that traversal. Partitioned paths
// already use the placement identity in their hit payload.
[[nodiscard]] UInt continuation_source_object(
    const SurfaceGeometryContext &surface) noexcept {
  const auto &sample = surface.bounce.sample;
  if (!sample.volume.enabled() || surface.bounce.partition_hit) {
    return surface.traversal_source_object();
  }
  return sample.invocation.config.scene->traversal_instance_buffer
      ->read(surface.point.instance_id).source_object_index;
}

[[nodiscard]] bool should_outline_simd_bsdf(const PathKernelConfig &config) noexcept {
  if (!config.scene || !static_cast<bool>(config.scene->device) ||
      !platform::execution_policy(config.scene->device).is_wide_cpu()) {
    return false;
  }
  return config.tuning.simd_outline_bsdf;
}

} // namespace

namespace surface_transport = integrators::transport::surface;
namespace closure = shaders::closure;
namespace abi = compiler::svm;
namespace path = integrators::transport::state;

namespace {
constexpr auto classic_bssrdf_mask =
    (shaders::closure::ClosureTypeMask{1u} << closure::type_bssrdf_burley) |
    (shaders::closure::ClosureTypeMask{1u} << closure::type_bssrdf_random_walk) |
    (shaders::closure::ClosureTypeMask{1u} << closure::type_bssrdf_random_walk_legacy) |
    (shaders::closure::ClosureTypeMask{1u} << closure::type_bssrdf_random_walk_skin);

struct SubsurfacePick {
  Bool selected = false;
  Float entry_weight = 1.f;
};

// Both continuation routes use the exact already-remapped closure variates.
// Reflection falls through to the ordinary BSDF. Transmission enters the
// spatial BSSRDF and carries the sampled dielectric f*cos/pdf factor once.
[[nodiscard]] SubsurfacePick select_subsurface(
    SurfaceSample &out,const shaders::ShaderData &sd,const bsdf::ClosurePick &pick,
    shaders::closure::ClosureTypeMask types) noexcept {
  const auto &pool=*sd.closure;
  const auto sc=pool.common(pick.index);
  SubsurfacePick result;
  constexpr auto beam=shaders::closure::ClosureTypeMask{1u}<<closure::type_scattering_subsurface;
  if ((types&beam)!=0u) {
    $if(sc.type==closure::type_scattering_subsurface) {
      const auto params=pool.scattering(pick.index);
      const auto entry=bsdf::scattering_sample(sd,sc,params,pick.random,beam,physical_radiance);
      result.selected=(entry.pdf>0.f)&((entry.label&closure::label_transmit)!=0u);
      result.entry_weight=entry.value.x/max(entry.pdf,1.e-30f);
      out.bssrdf_method=static_cast<unsigned>(SurfaceBssrdfMethod::beam_diffusion);
      out.bssrdf_table=params.optical_table;
      out.bssrdf_albedo=params.primary;
      out.bssrdf_radius=params.secondary;
      out.bssrdf_normal=sc.N;
      out.bssrdf_ior=params.ior;
    };
  }
  // The classic layout stores alpha at byte 64. A beam-only kernel uses
  // two compact slots, so no wide-layout load may be emitted even behind
  // a runtime type test.
  if ((types & classic_bssrdf_mask)==0u) { return result; }
  $if(closure::is_bssrdf(sc.type)) {
    const auto bssrdf=pool.bssrdf(pick.index);
    out.bssrdf_method=static_cast<unsigned>(SurfaceBssrdfMethod::random_walk);
    $switch(sc.type) {
      $case(closure::type_bssrdf_burley) {
        out.bssrdf_method=static_cast<unsigned>(SurfaceBssrdfMethod::burley);
      };
      $case(closure::type_bssrdf_random_walk_legacy) {
        out.bssrdf_method=static_cast<unsigned>(SurfaceBssrdfMethod::random_walk_legacy);
      };
      $case(closure::type_bssrdf_random_walk_skin) {
        out.bssrdf_method=static_cast<unsigned>(SurfaceBssrdfMethod::random_walk_skin);
      };
      $default {};
    };
    out.bssrdf_radius=bssrdf.param.radius;
    out.bssrdf_albedo=bssrdf.param.albedo;
    out.bssrdf_normal=sc.N;
    out.bssrdf_ior=bssrdf.param.ior;
    out.bssrdf_roughness=bssrdf.param.alpha;
    out.bssrdf_anisotropy=bssrdf.param.anisotropy;
    result.selected=true;
  };
  return result;
}
} // namespace

void update_caustic_path_flags(PathSampleContext &sample,
                               const SurfaceGeometryContext &surface,
                               const PathKernelConfig &config,
                               Expr<std::uint32_t> prev_flags,
                               Expr<std::uint32_t> label,
                               Expr<bool> sms_caster_eligible) noexcept {
  $if((label & closure::label_transparent) == 0u) {
    const auto obj_flags =
        surface.source_object_flags
            ? *surface.source_object_flags
            : config.scene->shader_runtime->objects->object_flag_buffer->read(
                  surface.source_object_index);
    const auto on_receiver =
        (obj_flags &
         static_cast<std::uint32_t>(abi::SD_OBJECT_CAUSTICS_RECEIVER)) != 0u;
    const auto on_caster =
        (obj_flags &
         static_cast<std::uint32_t>(abi::SD_OBJECT_CAUSTICS_CASTER)) != 0u;
    // A visible point owns all successive marked specular interfaces until
    // the first non-interface scatter. Transparent/null events leave it alone.
    const auto parent_mask = path_flag::caustic_receiver_parent |
                             path_flag::caustic_caster_chain;
    const auto from_recv_or_chain = (prev_flags & parent_mask) != 0u;
    const auto specular_interface =
        ((label & (closure::label_glossy | closure::label_singular)) != 0u) &
        ((label & closure::label_diffuse) == 0u);
    const auto eligible_bounce = config.photon_map
        ? specular_interface
        : (config.tracks_caustic_receivers()
               ? (sms_caster_eligible &
                  ((label & (closure::label_transmit | closure::label_glossy |
                             closure::label_singular)) != 0u) &
                  ((label & closure::label_diffuse) == 0u))
               : ((label & closure::label_transmit) != 0u));
    const auto enter_or_keep_chain =
        on_caster & from_recv_or_chain & eligible_bounce;
    const auto chosen = config.photon_map
                            ? ((prev_flags & path_flag::photon_visible_point) != 0u)
                            : Bool{true};
    const auto enter_recv_parent =
        !enter_or_keep_chain & on_receiver & chosen &
        ((label & (closure::label_diffuse | closure::label_glossy)) != 0u) &
        ((label & closure::label_transmit) == 0u);
    sample.path_flags &=
        ~(path_flag::caustic_receiver_parent | path_flag::caustic_caster_chain);
    if (config.photon_map) { sample.path_flags &= ~path_flag::photon_visible_point; }
    $if(enter_or_keep_chain) {
      sample.path_flags |= path_flag::caustic_caster_chain;
    }
    $elif(enter_recv_parent) {
      sample.path_flags |= path_flag::caustic_receiver_parent;
    };
  };
}

PreparedSurfaceScatter
PreparedSurfaceScatter::empty(const PathKernelConfig &config) noexcept {
  const bool spectral = config.is_spectral();
  PreparedSurfaceScatter out{
      .wo = make_float3(0.0f, 0.0f, 1.0f),
      .throughput_weight = SampledSpectrum::zero(config.spectral_dimension()),
      .diffuse_ratio = make_float3(0.0f),
      .glossy_ratio = make_float3(0.0f),
      .pdf = 0.0f,
      .average_roughness_squared = 0.0f,
      .shading_normal = make_float3(0.0f, 0.0f, 1.0f),
      .dP = 0.0f,
      .ray_length = 0.0f,
      .label = closure::label_none,
      .sd_flag = 0u,
      .bssrdf_sample = SurfaceSample::zero(
          config.spectrum.get(),
          config.scene && config.scene->has_dispersive_materials),
      .subsurface = false,
      .valid = false};
  if (spectral) {
    out.spectral_terminated_secondary.emplace(false);
  }
  if (config.needs_rough_dispersion_lane_pdf()) {
    out.xyz3_next_pdf_ratio.emplace(make_float3(1.0f));
  }
  if (config.tracks_caustic_receivers()) {
    out.sms_caster_eligible.emplace(false);
  }
  return out;
}

Bool PreparedSurfaceScatter::needs_triangle_ray_origin()
    const noexcept {
  return valid & (!subsurface) &
         ((label & closure::label_transparent) == 0u);
}

void PreparedSurfaceScatter::accept(
    const PreparedSurfaceScatter &other,
    bool include_bssrdf) noexcept {
  wo = other.wo;
  throughput_weight = other.throughput_weight;
  diffuse_ratio = other.diffuse_ratio;
  glossy_ratio = other.glossy_ratio;
  pdf = other.pdf;
  average_roughness_squared = other.average_roughness_squared;
  shading_normal = other.shading_normal;
  dP = other.dP;
  ray_length = other.ray_length;
  label = other.label;
  sd_flag = other.sd_flag;
  if (include_bssrdf) {
    bssrdf_sample = other.bssrdf_sample;
  }
  subsurface = other.subsurface;
  valid = other.valid;
  if (spectral_terminated_secondary.has_value() &&
      other.spectral_terminated_secondary.has_value()) {
    *spectral_terminated_secondary = *other.spectral_terminated_secondary;
  }
  if (sms_caster_eligible.has_value() &&
      other.sms_caster_eligible.has_value()) {
    *sms_caster_eligible = *other.sms_caster_eligible;
  }
  if (xyz3_next_pdf_ratio.has_value() &&
      other.xyz3_next_pdf_ratio.has_value()) {
    *xyz3_next_pdf_ratio = *other.xyz3_next_pdf_ratio;
  }
}

PreparedSurfaceScatter sample_surface_continuation(
    DirectLightingContext &context, const SurfaceState &population,
    bool may_have_bssrdf) noexcept {
  auto &sample = context.bounce.sample;
  const auto &config = sample.invocation.config;
  auto &sd = population.shader_data;
  const auto &kg = population.kernel_globals;
  const auto &pool = *sd.closure;
  const auto features = config.scene->shader_runtime->kernel_features;
  const bool bssrdf_enabled =
      may_have_bssrdf && ((features & shaders::kernel_feature_subsurface) != 0u);
  const bool spectral = sample.is_spectral();
  const bool xyz3 = sample.is_xyz3();

  auto out = PreparedSurfaceScatter::empty(config);
  if (config.tracks_caustic_receivers()) {
    *out.sms_caster_eligible =
        context.shading.populated_surface
            ? context.shading.populated_surface->has_sms_eligible_closure()
            : Bool{false};
  }
  out.shading_normal = sd.N;
  out.dP = sd.dP;
  out.ray_length = sd.ray_length;
  out.sd_flag = sd.flag;

  const std::uint32_t scatter_mask =
      bssrdf_enabled ? unsigned(abi::SD_BSDF | abi::SD_BSSRDF)
                     : unsigned(abi::SD_BSDF);
  $if((sd.flag & scatter_mask) != 0u) {
    const auto random = sample.surface_bsdf_sample();
    const auto pick = bsdf::pick_closure(sd, random);
    const auto sc = pool.common(pick.index);

    const bool outline_bsdf = should_outline_simd_bsdf(config);
    const auto sample_ordinary_bsdf = [&] noexcept {
      $outline_when_with_name(outline_bsdf, "simd_svm_bsdf_sample") {
        const auto bsdf = bsdf::sample_selected_closure(
            kg, sd, pick, population.closure_types);
        const auto non_zero_eval =
            spectral ? any_nonzero(*bsdf.evaluation.spectral_sum)
                     : any(bsdf.evaluation.sum != 0.0f);
        $if((bsdf.evaluation.pdf != 0.0f) & non_zero_eval &
            (bsdf.label != closure::label_none)) {
          out.wo = bsdf.wo;
          if (spectral && xyz3) {
            const auto collapse =
                bsdf.spectral_terminated_secondary.value_or(Bool{false});
            *out.spectral_terminated_secondary = collapse;
            const auto &spec = sample.spectrum();
            const auto swl = sample.effective_wavelengths();
            const Float hero_w =
                bsdf.evaluation.spectral_sum->hero() /
                max(bsdf.evaluation.pdf, 1.0e-30f);
            if (out.xyz3_next_pdf_ratio.has_value() &&
                sample.spectrum_state.pdf_ratio.has_value() &&
                bsdf.evaluation.spectral_lane_pdf.has_value()) {
              const Float3 f_xyz =
                  spec.from_eval_order(*bsdf.evaluation.spectral_sum, swl).vec3();
              const Float3 p_xyz = max(
                  spec.from_eval_order(*bsdf.evaluation.spectral_lane_pdf, swl)
                      .vec3(),
                  make_float3(0.0f));
              const Float3 &r = *sample.spectrum_state.pdf_ratio;
              const Float r_sum = max(r.x + r.y + r.z, 1.0e-30f);
              const Float p_bar_raw = dot(r, p_xyz) / r_sum;
              const Float p_bar = select(
                  p_bar_raw, bsdf.evaluation.pdf,
                  sample.spectral_secondary_terminated());
              const Float3 next_r_raw = r * p_xyz;
              const Float next_sum =
                  next_r_raw.x + next_r_raw.y + next_r_raw.z;
              const Float3 next_r_norm = select(
                  make_float3(1.0f),
                  next_r_raw * (3.0f / max(next_sum, 1.0e-30f)),
                  next_sum > 1.0e-30f);
              *out.xyz3_next_pdf_ratio = select(
                  next_r_norm, r, sample.spectral_secondary_terminated());
              out.throughput_weight = SampledSpectrum::from_vec3(
                  select(f_xyz / max(p_bar, 1.0e-30f), make_float3(hero_w),
                         collapse));
              out.pdf = select(p_bar, bsdf.evaluation.pdf, collapse);
            } else {
              const Float3 f_xyz =
                  spec.from_eval_order(*bsdf.evaluation.spectral_sum, swl).vec3();
              out.throughput_weight = SampledSpectrum::from_vec3(
                  select(f_xyz / bsdf.evaluation.pdf, make_float3(hero_w),
                         collapse));
              out.pdf = bsdf.evaluation.pdf;
            }
          } else if (spectral) {
            out.throughput_weight =
                *bsdf.evaluation.spectral_sum / bsdf.evaluation.pdf;
            *out.spectral_terminated_secondary =
                bsdf.spectral_terminated_secondary.value_or(Bool{false});
            out.pdf = bsdf.evaluation.pdf;
          } else {
            out.throughput_weight = SampledSpectrum::from_vec3(
                bsdf.evaluation.sum / bsdf.evaluation.pdf);
            out.pdf = bsdf.evaluation.pdf;
          }
          out.average_roughness_squared =
              bsdf.evaluation.average_roughness_squared;
          out.label = bsdf.label;
          $if(sample.path_depth == 0u) {
            if (spectral) {
              const auto eff_term =
                  xyz3
                      ? Bool{false}
                      : (sample.spectral_secondary_terminated() |
                         bsdf.spectral_terminated_secondary.value_or(
                             Bool{false}));
              out.diffuse_ratio = spec_component_ratio(
                  *bsdf.evaluation.spectral_diffuse,
                  *bsdf.evaluation.spectral_sum, eff_term);
              out.glossy_ratio = spec_component_ratio(
                  *bsdf.evaluation.spectral_glossy,
                  *bsdf.evaluation.spectral_sum, eff_term);
            } else {
              out.diffuse_ratio = config.light_transport.light_component_ratio(
                  bsdf.evaluation.diffuse, bsdf.evaluation.sum);
              out.glossy_ratio = config.light_transport.light_component_ratio(
                  bsdf.evaluation.glossy, bsdf.evaluation.sum);
            }
          };
          out.valid = true;
        };
      };
    };

    if (bssrdf_enabled) {
      const auto choice=select_subsurface(out.bssrdf_sample,sd,pick,population.closure_types);
      $if(choice.selected) {
        if (spectral) {
          out.throughput_weight = sample.spectrum_from_eval(
              bsdf::bssrdf_sample_weight_spectral(
                  sd, pick.index, sample.spectrum(),
                  sample.effective_wavelengths()));
        } else {
          const auto bssrdf_w =
              bsdf::bssrdf_sample_weight(sd, pick.index);
          out.throughput_weight = SampledSpectrum::from_vec3(bssrdf_w);
        }
        out.throughput_weight *= choice.entry_weight;
        out.subsurface = true;
        out.valid = true;
      }
      $else { sample_ordinary_bsdf(); };
    } else {
      sample_ordinary_bsdf();
    }
  };
  return out;
}

SurfaceScatterStage::Result commit_surface_continuation(
    DirectLightingContext &context,
    const PreparedSurfaceScatter &prepared,
    bool may_have_bssrdf) noexcept {
  auto &sample = context.bounce.sample;
  const auto &config = sample.invocation.config;
  const auto &parameters = sample.invocation.parameters;
  const auto features = config.scene->shader_runtime->kernel_features;
  const bool bssrdf_enabled =
      may_have_bssrdf && ((features & shaders::kernel_feature_subsurface) != 0u);
  const path::Limits limits{
      .maximum = parameters.max_bounces,
      .maximum_diffuse = parameters.max_diffuse_bounces,
      .maximum_glossy = parameters.max_glossy_bounces,
      .maximum_transmission = parameters.max_transmission_bounces,
      .maximum_transparent = parameters.transparent_max_bounces,
      .surface_reflection_limit = config.surface_reflection_limit};
  const auto path_state = [&] noexcept -> path::State {
    return {.flag = sample.path_flags,
            .visibility = sample.path_visibility,
            .bounce = sample.path_depth,
            .diffuse_bounce = sample.diffuse_depth,
            .glossy_bounce = sample.glossy_depth,
            .transmission_bounce = sample.transmission_depth,
            .transparent_bounce = sample.transparent_depth,
            .rng_offset = sample.path_rng_offset,
            .portal_bounce = UInt{0u}};
  };
  const auto store_path = [&](const path::State &next) noexcept {
    sample.path_flags = next.flag;
    sample.path_visibility = next.visibility;
    sample.path_depth = next.bounce;
    sample.diffuse_depth = next.diffuse_bounce;
    sample.glossy_depth = next.glossy_bounce;
    sample.transmission_depth = next.transmission_bounce;
    sample.transparent_depth = next.transparent_bounce;
    sample.path_rng_offset = next.rng_offset;
  };

  const auto commit_bsdf = [&] noexcept {
    const auto transparent = (prepared.label & closure::label_transparent) != 0u;
    $if(transparent) {
      sample.ray->set_t_min(surface_ray::intersection_t_offset(
          max(sample.ray->t_min(), prepared.ray_length)));
    }
    $else {
      const auto D = normalize(prepared.wo);
      sample.ray = make_ray(context.surface.make_ray_origin(D), D, 0.0f,
                            ray_maximum);
      sample.ray_dP = prepared.dP;
      sample.ray_dD = integrators::transport::differentials::widen_direction(
          sample.ray_dD, prepared.average_roughness_squared);
    };
    if (sample.is_xyz3()) {
      const auto collapse =
          prepared.spectral_terminated_secondary.value_or(Bool{false});
      $if(collapse) {
        sample.collapse_to_hero(prepared.throughput_weight.hero());
      }
      $else {
        sample.throughput *= prepared.throughput_weight;
        if (sample.spectrum_state.pdf_ratio.has_value() &&
            prepared.xyz3_next_pdf_ratio.has_value()) {
          *sample.spectrum_state.pdf_ratio = *prepared.xyz3_next_pdf_ratio;
        }
      };
    } else {
      sample.throughput *= prepared.throughput_weight;
    }
    const auto &committed_pdf = prepared.pdf;
    $if(sample.path_depth == 0u) {
      sample.path_diffuse_weight = prepared.diffuse_ratio;
      sample.path_glossy_weight = prepared.glossy_ratio;
    };
    $if(!transparent) {
      sample.previous_bsdf_pdf = committed_pdf;
      if (config.has_filter_glossy) {
        sample.minimum_bsdf_pdf = min(committed_pdf, sample.minimum_bsdf_pdf);
      }
      sample.previous_mis_origin_normal = prepared.shading_normal;
    };
    UInt prev_caustic_flags = 0u;
    if (config.caustics_active() || config.photon_map) {
      prev_caustic_flags = sample.path_flags;
    }
    store_path(path::next_surface(
        path_state(), prepared.label,
        (prepared.sd_flag & unsigned(abi::SD_BSDF_HAS_TRANSMISSION)) != 0u,
        Bool{false}, limits));
    if (config.caustics_active() || config.photon_map) {
      update_caustic_path_flags(
          sample, context.surface, config, prev_caustic_flags, prepared.label,
          prepared.sms_caster_eligible.value_or(Bool{false}));
    }
    if (sample.is_spectral() && !sample.is_xyz3() &&
        prepared.spectral_terminated_secondary.has_value()) {
      $if(*prepared.spectral_terminated_secondary) {
        sample.path_flags |=
            path_flag::spectral_collapsed;
        sample.throughput.terminate_secondary();
      };
    }
    if (config.scene->has_receiver_links) {
      $if(!transparent) {
        sample.light_receiver_object = context.surface.source_object_index;
      };
    }
    sample.ray_source_object = continuation_source_object(context.surface);
    sample.ray_source_primitive = context.surface.source_primitive_index;
    if (config.volume_state && config.scene->volume_metadata.outgoing_medium) {
      assign_outgoing_medium(*sample.volume.stack, context.surface, sample.ray->direction());
    } else if (config.volume_state) {
      config.volume_state->cross_surface(
          sample.volume, context.surface.volume_stack_entry,
          (prepared.sd_flag & unsigned(abi::SD_BACKFACING)) != 0u,
          context.surface.surface_has_volume, prepared.label);
    }
  };

  $if(prepared.valid) {
    if (bssrdf_enabled) {
      $if(prepared.subsurface) {
        sample.throughput *= prepared.throughput_weight;
        sample.path_rng_offset += path::bounce_dimension_count;
        sample.path_visibility &= ~path::visibility_camera;
        sample.ray_dP = prepared.dP;
      }
      $else { commit_bsdf(); };
    } else {
      commit_bsdf();
    }
  };

  return {.sample = prepared.bssrdf_sample,
          .subsurface = bssrdf_enabled ? prepared.subsurface : Bool{false},
          .valid = prepared.valid};
}

SurfaceScatterStage::Result emit_surface_scatter(
    DirectLightingContext &context, const SurfaceState &population) noexcept {
  auto &sample = context.bounce.sample;
  const auto &config = sample.invocation.config;
  const auto &parameters = sample.invocation.parameters;
  auto &sd = population.shader_data;
  const auto &kg = population.kernel_globals;
  const auto &pool = *sd.closure;
  const auto features = config.scene->shader_runtime->kernel_features;
  const auto has_portal = (features & shaders::kernel_feature_node_portal) != 0u;
  auto bssrdf_sample = SurfaceSample::zero(
      config.spectrum.get(),
      config.scene && config.scene->has_dispersive_materials);
  Bool subsurface = false;
  Bool valid = false;
  const path::Limits limits{
      .maximum = parameters.max_bounces,
      .maximum_diffuse = parameters.max_diffuse_bounces,
      .maximum_glossy = parameters.max_glossy_bounces,
      .maximum_transmission = parameters.max_transmission_bounces,
      .maximum_transparent = parameters.transparent_max_bounces,
      .surface_reflection_limit = config.surface_reflection_limit};
  const auto trace = [&](trace_schema::EventSlot slot, Float3 value) noexcept {
    sample.trace_write_event(context.bounce.path_step, slot, value);
  };
  const auto path_state = [&] noexcept -> path::State {
    return {.flag = sample.path_flags, .visibility = sample.path_visibility,
            .bounce = sample.path_depth, .diffuse_bounce = sample.diffuse_depth,
            .glossy_bounce = sample.glossy_depth,
            .transmission_bounce = sample.transmission_depth,
            .transparent_bounce = sample.transparent_depth,
            .rng_offset = sample.path_rng_offset,
            .portal_bounce = has_portal ? sample.portal_depth : UInt{0u}};
  };
  const auto store_path = [&](const path::State &next) noexcept {
    sample.path_flags = next.flag;
    sample.path_visibility = next.visibility;
    sample.path_depth = next.bounce;
    sample.diffuse_depth = next.diffuse_bounce;
    sample.glossy_depth = next.glossy_bounce;
    sample.transmission_depth = next.transmission_bounce;
    sample.transparent_depth = next.transparent_bounce;
    sample.path_rng_offset = next.rng_offset;
    if (has_portal) sample.portal_depth = next.portal_bounce;
  };

  // integrate_surface_bsdf_bssrdf_bounce: reject before the random lookup or
  // closure[0] access. All selected indices belong to the initialized prefix.
  $if((sd.flag & unsigned(abi::SD_BSDF | abi::SD_BSSRDF)) != 0u) {
    const auto random = config.path_trace_enabled
        ? context.shading.bsdf_sample : sample.surface_bsdf_sample();
    const auto pick = bsdf::pick_closure(sd, random);
    const auto sc = pool.common(pick.index);
    if (config.path_trace_enabled) {
      trace(trace_schema::EventSlot::closure_pick,
            make_float3(pick.index.cast<float>(),
                        sc.type.cast<float>(), sc.sample_weight));
      trace(trace_schema::EventSlot::closure_random, pick.random);
      trace(trace_schema::EventSlot::closure_weight, sc.weight);
      trace(trace_schema::EventSlot::closure_n, sc.N);
    }

    UInt label = closure::label_none;
    const bool outline_bsdf = should_outline_simd_bsdf(config);
  const bool spectral = sample.is_spectral();
  const bool xyz3 = sample.is_xyz3();
  const auto ordinary_bsdf = [&] noexcept {
      Float3 bsdf_wo = make_float3(0.0f);
      Float3 bsdf_sum = make_float3(0.0f);
      Float3 bsdf_diffuse = make_float3(0.0f);
      Float3 bsdf_glossy = make_float3(0.0f);
      std::optional<SampledSpectrum> bsdf_spec_sum;
      std::optional<SampledSpectrum> bsdf_spec_diffuse;
      std::optional<SampledSpectrum> bsdf_spec_glossy;
      std::optional<SampledSpectrum> bsdf_lane_pdf;
      std::optional<Bool> bsdf_term_sec;
      if (spectral) {
        const auto dim = config.spectral_dimension();
        bsdf_spec_sum.emplace(SampledSpectrum::zero(dim));
        bsdf_spec_diffuse.emplace(SampledSpectrum::zero(dim));
        bsdf_spec_glossy.emplace(SampledSpectrum::zero(dim));
        if (config.needs_rough_dispersion_lane_pdf()) {
          bsdf_lane_pdf.emplace(SampledSpectrum::zero(dim));
        }
        bsdf_term_sec.emplace(false);
      }
      Float bsdf_pdf = 0.0f;
      Float bsdf_avg_r2 = 0.0f;
      Float2 bsdf_sampled_roughness = make_float2(0.0f);
      Float bsdf_eta = 0.0f;
      UInt bsdf_label = closure::label_none;
      $outline_when_with_name(outline_bsdf, "simd_svm_bsdf_sample") {
        const auto bsdf = bsdf::sample_selected_closure(
            kg, sd, pick, population.closure_types);
        bsdf_wo = bsdf.wo;
        bsdf_sum = bsdf.evaluation.sum;
        bsdf_diffuse = bsdf.evaluation.diffuse;
        bsdf_glossy = bsdf.evaluation.glossy;
        if (spectral) {
          *bsdf_spec_sum = *bsdf.evaluation.spectral_sum;
          *bsdf_spec_diffuse = *bsdf.evaluation.spectral_diffuse;
          *bsdf_spec_glossy = *bsdf.evaluation.spectral_glossy;
          if (bsdf_lane_pdf.has_value()) {
            *bsdf_lane_pdf =
                bsdf.evaluation.spectral_lane_pdf.has_value()
                    ? *bsdf.evaluation.spectral_lane_pdf
                    : SampledSpectrum::constant(config.spectral_dimension(),
                                                bsdf.evaluation.pdf);
          }
          *bsdf_term_sec =
              bsdf.spectral_terminated_secondary.value_or(Bool{false});
        }
        bsdf_pdf = bsdf.evaluation.pdf;
        bsdf_avg_r2 = bsdf.evaluation.average_roughness_squared;
        bsdf_sampled_roughness = bsdf.sampled_roughness;
        bsdf_eta = bsdf.eta;
        bsdf_label = bsdf.label;
      };
      // Native rejection is exactly zero PDF or zero BsdfEval. Do not add a
      // selected-weight, positive-PDF, finite or nonnegative-throughput guard.
      const auto non_zero_eval =
          spectral ? any_nonzero(*bsdf_spec_sum) : any(bsdf_sum != 0.0f);
      $if((bsdf_pdf != 0.0f) & non_zero_eval) {
        label = bsdf_label;
        if (config.path_trace_enabled) {
          trace(trace_schema::EventSlot::bsdf_meta,
                make_float3(bsdf_pdf, bsdf_pdf, label.cast<float>()));
          trace(trace_schema::EventSlot::bsdf_wo, bsdf_wo);
          trace(trace_schema::EventSlot::bsdf_eval,
                spectral ? sample.reflectance_to_rgb(
                               sample.spectrum_from_eval(*bsdf_spec_sum))
                         : bsdf_sum);
          trace(trace_schema::EventSlot::bsdf_roughness_eta,
                make_float3(bsdf_sampled_roughness, bsdf_eta));
        }
        const auto transparent = (label & closure::label_transparent) != 0u;
        $if(transparent) {
          // No direction normalization, geometry fetch/offset or differential
          // widening occurs on this edge of the original integrator.
          sample.ray->set_t_min(surface_ray::intersection_t_offset(
              max(sample.ray->t_min(), sd.ray_length)));
        }
        $else {
          const auto D = normalize(bsdf_wo);
          sample.ray = make_ray(context.surface.make_ray_origin(D), D, 0.0f, ray_maximum);
          sample.ray_dP = sd.dP;
          sample.ray_dD = integrators::transport::differentials::widen_direction(
              sample.ray_dD, bsdf_avg_r2);
        };
        Float committed_pdf = bsdf_pdf;
        if (spectral && xyz3) {
          $if(*bsdf_term_sec) {
            sample.collapse_to_hero(bsdf_spec_sum->hero() /
                                    max(bsdf_pdf, 1.0e-30f));
          }
          $else {
            committed_pdf = sample.update_rough_dispersion_mis(
                *bsdf_spec_sum, bsdf_pdf, bsdf_lane_pdf);
          };
        } else if (spectral) {
          sample.throughput *= *bsdf_spec_sum / bsdf_pdf;
        } else {
          sample.throughput.vec3() *= bsdf_sum / bsdf_pdf;
        }
        // This renderer exposes the complete light-pass contract. Native
        // first-bounce weights include transparent closures and are reduced
        // only inside the first-bounce predicate.
        $if(sample.path_depth == 0u) {
          if (spectral) {
            const auto eff_term =
                xyz3 ? Bool{false}
                     : (sample.spectral_secondary_terminated() | *bsdf_term_sec);
            sample.path_diffuse_weight = spec_component_ratio(
                *bsdf_spec_diffuse, *bsdf_spec_sum, eff_term);
            sample.path_glossy_weight = spec_component_ratio(
                *bsdf_spec_glossy, *bsdf_spec_sum, eff_term);
          } else {
            sample.path_diffuse_weight = config.light_transport.light_component_ratio(
                bsdf_diffuse, bsdf_sum);
            sample.path_glossy_weight = config.light_transport.light_component_ratio(
                bsdf_glossy, bsdf_sum);
          }
        };
        $if(!transparent) {
          sample.previous_bsdf_pdf = committed_pdf;
          if (config.has_filter_glossy || config.path_trace_enabled) {
            sample.minimum_bsdf_pdf = min(committed_pdf, sample.minimum_bsdf_pdf);
          }
          sample.previous_mis_origin_normal = sd.N;
        };
        UInt prev_caustic_flags = 0u;
        if (config.caustics_active() || config.photon_map) {
          prev_caustic_flags = sample.path_flags;
        }
        store_path(path::next_surface(path_state(), label,
            (sd.flag & unsigned(abi::SD_BSDF_HAS_TRANSMISSION)) != 0u,
            has_portal ? (sd.flag & unsigned(abi::SD_RAY_PORTAL)) != 0u : Bool{false}, limits));
        if (config.caustics_active() || config.photon_map) {
          const auto sms_eligible =
              (config.tracks_caustic_receivers() && context.shading.populated_surface)
                  ? context.shading.populated_surface
                        ->has_sms_eligible_closure()
                  : Bool{false};
          update_caustic_path_flags(sample, context.surface, config,
                                    prev_caustic_flags, label, sms_eligible);
        }
        if (spectral && !xyz3) {
          $if(*bsdf_term_sec) {
            sample.path_flags |=
                path_flag::spectral_collapsed;
            sample.throughput.terminate_secondary();
          };
        }
        // Traversal has already replaced Cycles' isect with this hit. The
        // split source-identity representation commits that same identity here.
        if (config.scene->has_receiver_links) {
          $if(!transparent) {
            sample.light_receiver_object = context.surface.source_object_index;
          };
        }
        sample.ray_source_object = continuation_source_object(context.surface);
        sample.ray_source_primitive = context.surface.source_primitive_index;
        if (config.path_trace_enabled) {
          trace(trace_schema::EventSlot::post_depth,
                make_float3(sample.path_depth.cast<float>(), sample.transparent_depth.cast<float>(),
                            sample.path_rng_offset.cast<float>()));
          trace(trace_schema::EventSlot::post_throughput,
                spectral ? sample.reflectance_to_rgb(sample.throughput)
                         : sample.throughput.vec3());
          trace(trace_schema::EventSlot::post_ray_p, sample.ray->origin());
          trace(trace_schema::EventSlot::post_ray_d, sample.ray->direction());
          trace(trace_schema::EventSlot::post_flags, sample.trace_uint32(sample.path_flags));
          trace(trace_schema::EventSlot::post_mis,
                make_float3(sample.previous_bsdf_pdf, sample.minimum_bsdf_pdf, sample.continuation_probability));
          trace(trace_schema::EventSlot::post_visibility, sample.trace_uint32(sample.path_visibility));
        }
      };
    };
    const auto portal_or_bsdf = [&] noexcept {
      // Host feature pruning happens before recording either portal branch or
      // its counter writes; non-portal scenes retain no live portal counter.
      if (has_portal) {
        $if(sc.type == closure::type_ray_portal) {
          surface_transport::RayPortalState state{
              .P = sample.ray->origin(), .D = sample.ray->direction(),
              .tmin = sample.ray->t_min(), .tmax = sample.ray->t_max(),
              .dP = sample.ray_dP,
              .throughput =
                  spectral ? make_float3(1.0f) : sample.throughput.vec3(),
              .isect_object = context.surface.source_object_index,
              .path = path_state()};
          label = surface_transport::continue_ray_portal(
              kg, sd, pick.index, context.surface.fetch_world_to_object(), state, limits);
          $if(label != closure::label_none) {
            sample.ray = make_ray(state.P, state.D, state.tmin, state.tmax);
            sample.ray_dP = state.dP;
            if (spectral) {
              sample.throughput *= sample.spectrum().decode_reflectance(
                  state.throughput, sample.effective_wavelengths());
            } else {
              sample.throughput = SampledSpectrum::from_vec3(state.throughput);
            }
            sample.ray_source_object =
                context.surface.bounce.partition_hit
                    ? select(state.isect_object,
                             context.surface.traversal_source_object(),
                             context.surface.bounce.partition_hit->is_partitioned())
                    : state.isect_object;
            sample.ray_source_primitive = context.surface.source_primitive_index;
            store_path(state.path);
          };
        }
        $else { ordinary_bsdf(); };
      } else {
        ordinary_bsdf();
      }
    };
    constexpr auto bssrdf_mask = classic_bssrdf_mask |
        (shaders::closure::ClosureTypeMask{1u} << closure::type_scattering_subsurface);
    const bool has_subsurface =
        ((features & shaders::kernel_feature_subsurface) != 0u) &&
        ((population.closure_types & bssrdf_mask) != 0ull);
    if (has_subsurface) {
      const auto choice=select_subsurface(bssrdf_sample,sd,pick,population.closure_types);
      $if(choice.selected) {
        if (spectral) {
          sample.throughput *= sample.spectrum_from_eval(
              bsdf::bssrdf_sample_weight_spectral(
                  sd, pick.index, sample.spectrum(),
                  sample.effective_wavelengths()));
        } else {
          const auto bssrdf_w =
              bsdf::bssrdf_sample_weight(sd, pick.index);
          sample.throughput *= SampledSpectrum::from_vec3(bssrdf_w);
        }
        sample.throughput *= choice.entry_weight;
        sample.path_rng_offset += path::bounce_dimension_count;
        sample.path_visibility &= ~path::visibility_camera;
        sample.ray_dP = sd.dP;
        subsurface = true;
        valid = true;
      }
      $else { portal_or_bsdf(); };
    } else {
      portal_or_bsdf();
    }
    $if(label != closure::label_none) {
      valid = true;
      if (config.volume_state && config.scene->volume_metadata.outgoing_medium) {
        assign_outgoing_medium(*sample.volume.stack, context.surface, sample.ray->direction());
      } else if (config.volume_state) {
        config.volume_state->cross_surface(sample.volume, context.surface.volume_stack_entry,
            (sd.flag & unsigned(abi::SD_BACKFACING)) != 0u, context.surface.surface_has_volume, label);
      }
    };
  };
  return {.sample = std::move(bssrdf_sample), .subsurface = std::move(subsurface), .valid = std::move(valid)};
}

namespace {

class SurfaceScatterStageImpl final : public SurfaceScatterStage {

public:
  Result emit(DirectLightingContext &context) const noexcept override {
    LUISA_ASSERT(
        context.shading.populated_surface != nullptr,
        "Native continuation requires the retained surface population.");
    const auto native =
        context.shading.populated_surface->native_surface_state();
    LUISA_ASSERT(native.has_value(), "Missing native ShaderData consumer.");
    return emit_surface_scatter(context, *native);
  }
};

[[nodiscard]] path::Limits make_scatter_limits(
    const PathKernelConfig &config,
    const Var<RenderKernelParameters> &parameters) noexcept {
  return {.maximum = parameters.max_bounces,
          .maximum_diffuse = parameters.max_diffuse_bounces,
          .maximum_glossy = parameters.max_glossy_bounces,
          .maximum_transmission = parameters.max_transmission_bounces,
          .maximum_transparent = parameters.transparent_max_bounces,
          .surface_reflection_limit = config.surface_reflection_limit};
}

[[nodiscard]] path::State load_scatter_path_state(
    const PathSampleContext &sample, bool has_portal) noexcept {
  return {.flag = sample.path_flags,
          .visibility = sample.path_visibility,
          .bounce = sample.path_depth,
          .diffuse_bounce = sample.diffuse_depth,
          .glossy_bounce = sample.glossy_depth,
          .transmission_bounce = sample.transmission_depth,
          .transparent_bounce = sample.transparent_depth,
          .rng_offset = sample.path_rng_offset,
          .portal_bounce = has_portal ? sample.portal_depth : UInt{0u}};
}

void store_scatter_path_state(PathSampleContext &sample, bool has_portal,
                              const path::State &next) noexcept {
  sample.path_flags = next.flag;
  sample.path_visibility = next.visibility;
  sample.path_depth = next.bounce;
  sample.diffuse_depth = next.diffuse_bounce;
  sample.glossy_depth = next.glossy_bounce;
  sample.transmission_depth = next.transmission_bounce;
  sample.transparent_depth = next.transparent_bounce;
  sample.path_rng_offset = next.rng_offset;
  if (has_portal) {
    sample.portal_depth = next.portal_bounce;
  }
}

void apply_portal_continuation(DirectLightingContext &context,
                               const shaders::KernelGlobals &kg,
                               shaders::ShaderData &sd,
                               const bsdf::ClosurePick &pick,
                               const path::Limits &limits, bool has_portal,
                               UInt &label) noexcept {
  auto &sample = context.bounce.sample;
  const bool spectral = sample.is_spectral();
  surface_transport::RayPortalState state{
      .P = sample.ray->origin(),
      .D = sample.ray->direction(),
      .tmin = sample.ray->t_min(),
      .tmax = sample.ray->t_max(),
      .dP = sample.ray_dP,
      .throughput = spectral ? make_float3(1.0f) : sample.throughput.vec3(),
      .isect_object = context.surface.source_object_index,
      .path = load_scatter_path_state(sample, has_portal)};
  label = surface_transport::continue_ray_portal(
      kg, sd, pick.index, context.surface.fetch_world_to_object(), state, limits);
  $if(label != closure::label_none) {
    sample.ray = make_ray(state.P, state.D, state.tmin, state.tmax);
    sample.ray_dP = state.dP;
    if (spectral) {
      sample.throughput *= sample.spectrum().decode_reflectance(
          state.throughput, sample.effective_wavelengths());
    } else {
      sample.throughput = SampledSpectrum::from_vec3(state.throughput);
    }
    sample.ray_source_object =
        context.surface.bounce.partition_hit
            ? select(state.isect_object,
                     context.surface.traversal_source_object(),
                     context.surface.bounce.partition_hit->is_partitioned())
            : state.isect_object;
    sample.ray_source_primitive = context.surface.source_primitive_index;
    store_scatter_path_state(sample, has_portal, state.path);
  };
}

void apply_continuation_medium(const PathKernelConfig &config,
                               PathSampleContext &sample,
                               const SurfaceGeometryContext &surface,
                               Expr<std::uint32_t> sd_flag,
                               Expr<std::uint32_t> label) noexcept {
  if (config.volume_state && config.scene->volume_metadata.outgoing_medium) {
    assign_outgoing_medium(*sample.volume.stack, surface, sample.ray->direction());
  } else if (config.volume_state) {
    config.volume_state->cross_surface(
        sample.volume, surface.volume_stack_entry,
        (sd_flag & unsigned(abi::SD_BACKFACING)) != 0u,
        surface.surface_has_volume, label);
  }
}

} // namespace

Bool emit_transparent_surface_continuation(
    DirectLightingContext &context, const SurfaceState &native) noexcept {
  constexpr auto transparent_bit =
      shaders::closure::ClosureTypeMask{1u} << closure::type_transparent;
  constexpr auto portal_bit =
      shaders::closure::ClosureTypeMask{1u} << closure::type_ray_portal;
  const bool has_transparent = (native.closure_types & transparent_bit) != 0ull;
  auto &sample = context.bounce.sample;
  const auto &config = sample.invocation.config;
  const auto features = config.scene->shader_runtime->kernel_features;
  const bool has_portal =
      ((features & shaders::kernel_feature_node_portal) != 0u) &&
      ((native.closure_types & portal_bit) != 0ull);
  if (!has_transparent && !has_portal) {
    return Bool{false};
  }

  const auto &parameters = sample.invocation.parameters;
  auto &sd = native.shader_data;
  const auto &kg = native.kernel_globals;
  const auto &pool = *sd.closure;
  const auto limits = make_scatter_limits(config, parameters);
  const bool spectral = sample.is_spectral();
  const bool xyz3 = sample.is_xyz3();
  Bool continued = false;

  $if((sd.flag & unsigned(abi::SD_BSDF | abi::SD_BSSRDF)) != 0u) {
    const auto random = config.path_trace_enabled
        ? context.shading.bsdf_sample : sample.surface_bsdf_sample();
    const auto pick = bsdf::pick_closure(sd, random);
    const auto sc = pool.common(pick.index);
    UInt label = closure::label_none;

    const auto try_transparent = [&]() noexcept {
      if (!has_transparent) {
        return;
      }
      $if(sc.type == closure::type_transparent) {
        const auto bsdf = bsdf::sample_selected_closure(kg, sd, pick, transparent_bit);
        const auto non_zero_eval =
            spectral ? any_nonzero(*bsdf.evaluation.spectral_sum)
                     : any(bsdf.evaluation.sum != 0.0f);
        $if((bsdf.evaluation.pdf != 0.0f) & non_zero_eval) {
          label = bsdf.label;
          sample.ray->set_t_min(surface_ray::intersection_t_offset(
              max(sample.ray->t_min(), sd.ray_length)));
          if (spectral && xyz3) {
            const Bool term_sec =
                bsdf.spectral_terminated_secondary.value_or(Bool{false});
            $if(term_sec) {
              sample.collapse_to_hero(bsdf.evaluation.spectral_sum->hero() /
                                      max(bsdf.evaluation.pdf, 1.0e-30f));
            }
            $else {
              static_cast<void>(sample.update_rough_dispersion_mis(
                  *bsdf.evaluation.spectral_sum, bsdf.evaluation.pdf,
                  bsdf.evaluation.spectral_lane_pdf));
            };
          } else if (spectral) {
            sample.throughput *= *bsdf.evaluation.spectral_sum / bsdf.evaluation.pdf;
          } else {
            sample.throughput.vec3() *= bsdf.evaluation.sum / bsdf.evaluation.pdf;
          }
          store_scatter_path_state(
              sample, has_portal,
              path::next_surface(
                  load_scatter_path_state(sample, has_portal), label,
                  (sd.flag & unsigned(abi::SD_BSDF_HAS_TRANSMISSION)) != 0u,
                  has_portal ? (sd.flag & unsigned(abi::SD_RAY_PORTAL)) != 0u
                             : Bool{false},
                  limits));
          if (spectral && !xyz3) {
            $if(bsdf.spectral_terminated_secondary.value_or(Bool{false})) {
              sample.path_flags |= path_flag::spectral_collapsed;
              sample.throughput.terminate_secondary();
            };
          }
          sample.ray_source_object = continuation_source_object(context.surface);
          sample.ray_source_primitive = context.surface.source_primitive_index;
        };
      };
    };

    if (has_portal) {
      $if(sc.type == closure::type_ray_portal) {
        apply_portal_continuation(context, kg, sd, pick, limits, has_portal, label);
      }
      $else { try_transparent(); };
    } else {
      try_transparent();
    }

    $if(label != closure::label_none) {
      continued = true;
      apply_continuation_medium(config, sample, context.surface, sd.flag, label);
    };
  };
  return continued;
}

std::unique_ptr<SurfaceScatterStage> make_surface_scatter_stage() {
  return std::make_unique<SurfaceScatterStageImpl>();
}

} // namespace psycles::render::detail
