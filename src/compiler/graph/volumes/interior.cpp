#include <psycles/compiler/graph/volumes/interior.h>

#include <psycles/compiler/graph/core_nodes.h>

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <utility>

namespace psycles::compiler::volumes {

std::optional<scene::OutputRef> interior(
    scene::ShaderGraph &graph, std::string label, Vec3f color,
    Vec3f scatter, float anisotropy, float inv_depth) {
    using scene::SocketValue;
    // Compute the per-depth optical thickness first. A clear dielectric
    // needs no volume, stack boundary or extra renderer feature.
    const auto loss = [](float t) { return -std::log(std::clamp(t, 1e-30f, 1.f)); };
    const Vec3f sigma_s{std::max(0.f, scatter.x), std::max(0.f, scatter.y),
                        std::max(0.f, scatter.z)};
    const Vec3f a{loss(color.x) - sigma_s.x, loss(color.y) - sigma_s.y,
                  loss(color.z) - sigma_s.z};
    const float shift = -std::min({0.f, a.x, a.y, a.z});
    if (std::max({a.x, a.y, a.z, sigma_s.x, sigma_s.y, sigma_s.z}) == 0.f) return std::nullopt;
    if (!(inv_depth > 0.f) || !std::isfinite(inv_depth)) {
        throw std::invalid_argument{"Invalid transmission depth"};
    }
    const auto id = graph.add_node(node_type::volume_coefficients, std::move(label));
    static_cast<void>(graph.set_input(id, "ScatterCoefficients", SocketValue::vector({
        sigma_s.x * inv_depth, sigma_s.y * inv_depth, sigma_s.z * inv_depth})));
    static_cast<void>(graph.set_input(id, "AbsorptionCoefficients", SocketValue::vector({
        (a.x + shift) * inv_depth, (a.y + shift) * inv_depth, (a.z + shift) * inv_depth})));
    static_cast<void>(graph.set_input(
        id, "Anisotropy", SocketValue::floating(std::clamp(anisotropy, -1.f, 1.f))));
    return scene::OutputRef{id, "Volume"};
}

} // namespace psycles::compiler::volumes
