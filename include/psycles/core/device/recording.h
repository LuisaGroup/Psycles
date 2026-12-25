/* SPDX-FileCopyrightText: 2026 Psycles Contributors
 *
 * SPDX-License-Identifier: Apache-2.0 */

#pragma once

#include <psycles/core/device/features.h>

#include <any>
#include <map>
#include <type_traits>
#include <unordered_map>
#include <utility>

namespace psycles::core::device {

// Thread-local active feature set installed while recording a kernel. Before
// any guard is entered, the conservative default (every optional feature off)
// is returned.
[[nodiscard]] const FeatureSet &active_features() noexcept;

// Host-only. Bind one immutable feature set and its ASTs while recording.
// Nested recordings never share specializations. Kernel builders keep shared
// ownership of callees, so clearing the lookup table cannot invalidate a kernel.
class RecordingScope final {
  const RecordingScope *_previous;
  const FeatureSet &_features;
  const bool _native_sfu;
  const std::any _policy;
  mutable std::unordered_map<const void *, std::any> _records;

  [[nodiscard]] static const std::any *active_policy() noexcept;
  [[nodiscard]] static std::any *slot(const void *site) noexcept;
  template<typename Factory>
  friend auto record_once(Factory) noexcept;
  template<typename Key, typename Factory>
  friend auto record_variant(const Key &, Factory) noexcept;

public:
  explicit RecordingScope(const FeatureSet &features, bool native_sfu = true,
                          std::any policy = {}) noexcept;
  RecordingScope(const FeatureSet &&, bool = true, std::any = {}) = delete;
  ~RecordingScope() noexcept;
  RecordingScope(const RecordingScope &) = delete;
  RecordingScope &operator=(const RecordingScope &) = delete;

  // The renderer owns the policy type. The recording only owns its lifetime.
  template<typename Policy>
  [[nodiscard]] static const Policy *policy() noexcept {
    return std::any_cast<Policy>(active_policy());
  }

  [[nodiscard]] static bool native_sfu() noexcept;
  friend const FeatureSet &active_features() noexcept;
};

namespace detail {
// A factory type identifies a call site. Only its identity is global.
// The value lives in the active RecordingScope, never in this tag.
template<typename...>
inline constexpr unsigned char recording_site{};

} // namespace detail

// Unscoped callers (for example a standalone DSL probe) record a fresh
// function. Return by value so callers cannot retain a reference to a scope.
template<typename Factory>
[[nodiscard]] auto record_once(Factory build) noexcept {
  static_assert(std::is_empty_v<Factory>,
                "Captured specialization inputs need an explicit key");
  using Value = std::invoke_result_t<Factory>;
  auto *slot = RecordingScope::slot(&detail::recording_site<Factory>);
  if (!slot) { return build(); }
  if (!slot->has_value()) { slot->template emplace<Value>(build()); }
  return std::any_cast<const Value &>(*slot);
}

// The key must describe every varying host input captured by the factory.
// Buffers, parameters and scene data are arguments of the recorded function.
template<typename Key, typename Factory>
[[nodiscard]] auto record_variant(const Key &key, Factory build) noexcept {
  using Value = std::invoke_result_t<Factory>;
  using Variants = std::map<Key, Value>;
  auto *slot = RecordingScope::slot(&detail::recording_site<Factory, Key>);
  if (!slot) { return build(); }
  if (!slot->has_value()) { slot->template emplace<Variants>(); }
  auto &variants = std::any_cast<Variants &>(*slot);
  auto it = variants.find(key);
  if (it == variants.end()) { it = variants.emplace(key, build()).first; }
  return it->second;
}

} // namespace psycles::core::device
