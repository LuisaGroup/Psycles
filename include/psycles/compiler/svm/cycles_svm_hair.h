#pragma once

#include <psycles/compiler/svm/cycles_svm_types.h>

namespace psycles::compiler::cycles_svm {

// Extra Chiang parametrization outside Cycles' range. The three fields
// otherwise used only by Huang (R, TT, TRT) carry RGB stack offsets here.
// Existing Cycles payloads, including their numeric tags, remain unchanged.
inline constexpr auto standard_hair =
    static_cast<NodePrincipledHairParametrization>(0x100u);

} // namespace psycles::compiler::cycles_svm
