#pragma once

#include <psycles/platform/recording.h>
#include <psycles/render/schedule/recording_options.h>

namespace psycles::render {

[[nodiscard]] inline RecordingOptions recording_options() noexcept {
  if (const auto *options = platform::RecordingScope::policy<RecordingOptions>()) {
    return *options;
  }
  return {};
}

} // namespace psycles::render
