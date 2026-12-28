#include "surface.h"
#include "prefix.h"
#include "../bidir/surface.h"

#include "../../../schedule/contexts.h"

namespace psycles::render::detail::nrc {
namespace {

struct QueryPolicy {
  BufferView<NrcQueryRecordGpu> queries;
  std::uint32_t mode;
  float spread_threshold;
  bool ready;
};

class Path final : public SurfaceCachePath {
  QueryPolicy _policy;
  CachedPrefix _prefix;

public:
  explicit Path(QueryPolicy policy) noexcept : _policy{policy} {}

  [[nodiscard]] Bool replace_suffix(SurfaceGeometryContext &surface,
                                    SurfaceShadingState &shading) noexcept override {
    auto &bounce = surface.bounce;
    auto &sample = bounce.sample;
    if (!_policy.ready || !shading.populated_surface) { return false; }
    const auto native = shading.populated_surface->native_surface_state();
    if (!native) { return false; }

    // Emission and roulette are already complete. Use the retained
    // population without rerunning the shader or drawing any random numbers.
    const auto &sd = native->shader_data;
    const auto features = nrc_extract_surface_features(*sd.closure);
    $if(bounce.subsurface_exit) {
      _prefix.seen_rough = true;
    }
    $elif(features.has_bssrdf) {
      _prefix.observe_unqueried(
          sample.path_depth, bounce.hit->committed_ray_t,
          sample.mis_competition_skipped(), sample.previous_bsdf_pdf,
          -sample.ray->direction(), shading.shading_normal, Bool{false});
    }
    $elif(features.has_bsdf & !sample.terminate_after_transparent_requested() &
          !sample.terminate_on_next_surface_requested()) {
      Bool allow_query = Bool{true};
      if ((_policy.mode & 0xffu) == 0u) {
        const auto &cfg = sample.invocation.config;
        const auto &params = sample.invocation.parameters;
        const Bool blurred_fg =
            cfg.has_filter_glossy ? (surface.path_surface_query.glossy_filter_roughness > 0.0f)
                                  : Bool{false};
        const Bool lobe_near = nrc_lobe_cap_near(
            params, sample.diffuse_depth, sample.glossy_depth, sample.transmission_depth,
            cfg.surface_reflection_limit,
            !bidir::is_black(features.diffuse_albedo),
            !bidir::is_black(features.specular_albedo));
        const Bool portal_lp =
            (cfg.scene && nrc_scene_has_portal_light_path(*cfg.scene))
                ? (sample.portal_depth > 0u)
                : Bool{false};
        allow_query =
            ((sample.path_depth + 1u) < params.max_bounces) &
            !blurred_fg & !lobe_near & !portal_lp;
      }
      _prefix.surface(features, [] {}, [] {}, _policy.mode, 1u, _policy.spread_threshold,
                      sample.path_depth, bounce.hit->committed_ray_t,
                      sample.mis_competition_skipped(), sample.previous_bsdf_pdf,
                      surface.hit_position, -sample.ray->direction(), shading.shading_normal,
                      sample.throughput.vec3(), allow_query);
    };
    return nrc_query_is_valid(_prefix.query);
  }

  void complete(PathSampleContext &sample) noexcept override {
    // A miss or a purely delta path must also overwrite the previous
    // dispatch's record, so it cannot receive an unrelated cached suffix.
    _policy.queries->write(sample.invocation.pixel, _prefix.query);
  }
};

class Cache final : public SurfaceCache {
  QueryPolicy _policy;
public:
  explicit Cache(QueryPolicy policy) noexcept : _policy{policy} {}
  [[nodiscard]] std::unique_ptr<SurfaceCachePath> begin_path() const override {
    return std::make_unique<Path>(_policy);
  }
};

} // namespace

std::shared_ptr<const SurfaceCache> make_surface_cache(
    BufferView<NrcQueryRecordGpu> queries, std::uint32_t mode,
    float spread_threshold, bool ready) {
  return std::make_shared<Cache>(QueryPolicy{queries, mode, spread_threshold, ready});
}

} // namespace psycles::render::detail::nrc
