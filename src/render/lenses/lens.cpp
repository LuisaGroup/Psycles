#include "projection.h"

#include <stdexcept>
#include <string>

namespace psycles::render {

LensRegistry::LensRegistry() {
    register_plugin(detail::make_standard_lens());
    register_plugin(detail::make_classic_lens());
    register_plugin(detail::make_compound_lens());
    register_plugin(detail::make_opencv_pinhole_lens());
    register_plugin(detail::make_equidistant_lens());
}

LensRegistry &LensRegistry::instance() {
    static LensRegistry registry;
    return registry;
}

std::shared_ptr<const LensPlugin> LensRegistry::resolve(const scene::CameraDesc &camera) const {
    // The interchange tag describes the supplied calibration. Only this
    // adapter gives an unqualified scene a default optical implementation.
    std::string_view name = camera.lens_plugin;
    if (name.empty()) {
        name = "standard";
        if (camera.projection == scene::CameraProjection::perspective) {
            switch (camera.model.effective_kind()) {
                case scene::CameraModelKind::classic_3de: name = "classic_3de"; break;
                case scene::CameraModelKind::compound_lens: name = "compound_lens"; break;
                case scene::CameraModelKind::opencv_pinhole: name = "opencv_pinhole"; break;
                case scene::CameraModelKind::equidistant: name = "equidistant"; break;
                case scene::CameraModelKind::standard: break;
            }
        }
    }
    if (auto plugin = find(name)) return plugin;
    throw std::invalid_argument{"Unknown lens plugin '" + std::string{name} + "'."};
}

} // namespace psycles::render
