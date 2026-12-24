/* SPDX-FileCopyrightText: 2011-2022 Blender Foundation
 *
 * SPDX-License-Identifier: Apache-2.0 */

#include <psycles/render/math/fast_math.h>

namespace psycles::luisa_backend::cycles_fast_math::detail {

bool &native_sfu_fast_math_flag() noexcept {
  thread_local bool enabled = true;
  return enabled;
}

} // namespace psycles::luisa_backend::cycles_fast_math::detail
