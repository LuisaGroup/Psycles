#pragma once

#include <psycles/render/lenses/lens.h>
#include <memory>

namespace psycles::luisa_backend::detail {

[[nodiscard]] std::shared_ptr<const LensPlugin> make_standard_lens();
[[nodiscard]] std::shared_ptr<const LensPlugin> make_classic_lens();
[[nodiscard]] std::shared_ptr<const LensPlugin> make_compound_lens();

} // namespace psycles::luisa_backend::detail
