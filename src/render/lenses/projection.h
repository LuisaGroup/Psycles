#pragma once

#include <psycles/render/lenses/lens.h>
#include <memory>

namespace psycles::render::detail {

[[nodiscard]] std::shared_ptr<const LensPlugin> make_standard_lens();
[[nodiscard]] std::shared_ptr<const LensPlugin> make_classic_lens();
[[nodiscard]] std::shared_ptr<const LensPlugin> make_compound_lens();
[[nodiscard]] std::shared_ptr<const LensPlugin> make_opencv_pinhole_lens();
[[nodiscard]] std::shared_ptr<const LensPlugin> make_equidistant_lens();

} // namespace psycles::render::detail
