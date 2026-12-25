#pragma once

#include <psycles/core/device/recording.h>
#include <psycles/render/schedule/recording_options.h>

namespace psycles::render {

[[nodiscard]] inline RecordingOptions recording_options() noexcept {
  if (const auto *options = core::device::RecordingScope::policy<RecordingOptions>()) {
    return *options;
  }
  return {};
}

} // namespace psycles::render
