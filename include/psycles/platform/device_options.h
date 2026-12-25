/* SPDX-FileCopyrightText: 2026 Psycles Contributors
 *
 * SPDX-License-Identifier: Apache-2.0 */

#pragma once

#include <cstdint>

namespace psycles::platform {

// A request can narrow the capabilities of a device. The probe always has
// the final say on support, including for explicitly requested features.
enum class FeatureToggle : std::uint8_t {
  Auto = 0,
  Off = 1,
  On = 2,
};

struct DeviceFeatureOverrides {
  FeatureToggle shader_sin_2pi{FeatureToggle::Off};
  FeatureToggle prefetch_l2{FeatureToggle::Off};
  FeatureToggle stream_mem_op_atomic{FeatureToggle::Off};
  FeatureToggle memcpy_attributes{FeatureToggle::Off};
  FeatureToggle graph_recapture{FeatureToggle::Off};
  FeatureToggle cluster_launch{FeatureToggle::Off};
  FeatureToggle cuda_tile{FeatureToggle::Off};
  FeatureToggle green_context{FeatureToggle::Off};
  // Diagnostics: log the resolved core::device::FeatureSet at scene/session init.
  bool print_device_features:1{false};
};

// Auto permits direct transport after a successful capability probe. The
// ordinary upload and download paths also handle recoverable I/O failures.
enum class DStoragePathMode : std::uint8_t {
  Off = 0,
  Auto = 1,
};

} // namespace psycles::platform
