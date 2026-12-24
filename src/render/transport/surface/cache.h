#pragma once

#include <luisa/dsl/var.h>

#include <memory>

namespace psycles::luisa_backend::detail {

struct PathSampleContext;
struct SurfaceGeometryContext;
struct SurfaceShadingState;

// Host recorders only. The factory is optional and lives for the duration
// of kernel construction. A path records its decision after emission and
// roulette, before either local NEE or continuation consumes the closures.
class SurfaceCachePath {
public:
  virtual ~SurfaceCachePath() noexcept = default;
  [[nodiscard]] virtual luisa::compute::Var<bool> replace_suffix(
      SurfaceGeometryContext &surface, SurfaceShadingState &shading) noexcept = 0;
  virtual void complete(PathSampleContext &sample) noexcept = 0;
};

class SurfaceCache {
public:
  virtual ~SurfaceCache() noexcept = default;
  [[nodiscard]] virtual std::unique_ptr<SurfaceCachePath> begin_path() const = 0;
};

} // namespace psycles::luisa_backend::detail
