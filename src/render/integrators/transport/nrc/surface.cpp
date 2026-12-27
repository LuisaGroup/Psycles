#include "surface.h"
#include "prefix.h"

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
    $elif(features.has_bsdf & !sample.terminate_after_transparent_requested()) {
      _prefix.surface(features, [] {}, [] {}, _policy.mode, 1u, _policy.spread_threshold,
                      sample.path_depth, bounce.hit->committed_ray_t,
                      sample.mis_competition_skipped(), sample.previous_bsdf_pdf,
                      surface.hit_position, -sample.ray->direction(), shading.shading_normal,
                      sample.throughput.vec3());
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
