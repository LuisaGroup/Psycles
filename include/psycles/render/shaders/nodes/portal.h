#pragma once

namespace psycles::render::shaders {

// Portal coordinates map the rectangle to [-1,1]^2 in z=0. The normal
// points from the interior towards the environment. Multiplying by d.z
// avoids division by zero for parallel rays and preserves inclusive edges.
template<typename V>
[[nodiscard]] auto environment_portal_visible(const V &o, const V &d) noexcept {
    const auto x=o.x*d.z-o.z*d.x;
    const auto y=o.y*d.z-o.z*d.y;
    return (o.z<0.f) & (d.z>0.f) & (x>=-d.z) & (x<=d.z) & (y>=-d.z) & (y<=d.z);
}

} // namespace psycles::render::shaders
