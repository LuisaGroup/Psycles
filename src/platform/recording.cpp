/* SPDX-FileCopyrightText: 2026 Psycles Contributors
 *
 * SPDX-License-Identifier: Apache-2.0 */

#include <psycles/platform/recording.h>

namespace psycles::platform {
namespace {

// Luisa records on the calling thread. Keep only the binding thread-local,
// in one translation unit shared by DSL users and the rendering library.
thread_local const RecordingScope *current_recording = nullptr;
constexpr DeviceFeatureSet conservative{};

} // namespace

RecordingScope::RecordingScope(const DeviceFeatureSet &features, bool native_sfu,
                               std::any policy) noexcept
    : _previous{current_recording}, _features{features}, _native_sfu{native_sfu},
      _policy{std::move(policy)} {
  current_recording = this;
}

RecordingScope::~RecordingScope() noexcept {
  current_recording = _previous;
}

const std::any *RecordingScope::active_policy() noexcept {
  return current_recording ? &current_recording->_policy : nullptr;
}

std::any *RecordingScope::slot(const void *site) noexcept {
  return current_recording ? &current_recording->_records[site] : nullptr;
}

bool RecordingScope::native_sfu() noexcept {
  return !current_recording || current_recording->_native_sfu;
}

const DeviceFeatureSet &active_device_features() noexcept {
  return current_recording ? current_recording->_features : conservative;
}

} // namespace psycles::platform
