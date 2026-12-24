#pragma once

#include <psycles/core/plugin_registry.h>

#include <memory>
#include <string_view>

namespace psycles::luisa_backend::detail {

struct LuisaSceneData;
class CausticsSolver;

class CausticsSolverPlugin {
public:
  virtual ~CausticsSolverPlugin() noexcept = default;
  [[nodiscard]] virtual std::string_view name() const noexcept = 0;
  [[nodiscard]] virtual bool tracks_receiver() const noexcept { return false; }
  [[nodiscard]] virtual std::string_view fallback(const LuisaSceneData &) const noexcept {
    return {};
  }
  [[nodiscard]] virtual std::shared_ptr<const CausticsSolver> create() const = 0;
};

class CausticsSolverRegistry final : public core::PluginRegistry<CausticsSolverPlugin> {
  CausticsSolverRegistry() noexcept;

public:
  [[nodiscard]] static CausticsSolverRegistry &instance() noexcept;
  [[nodiscard]] std::shared_ptr<const CausticsSolverPlugin>
  resolve(std::string_view name, const LuisaSceneData &scene) const;
};

} // namespace psycles::luisa_backend::detail
