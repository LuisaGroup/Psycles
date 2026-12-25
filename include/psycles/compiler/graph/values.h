#pragma once

#include <psycles/compiler/graph/signal.h>
#include <psycles/scene/shader_graph.h>

#include <cstdint>
#include <optional>
#include <string>
#include <string_view>

namespace psycles::compiler::graph {

struct TypedOutput {
    scene::OutputRef ref;
    scene::SocketType type{scene::SocketType::floating};
};

// Scalar literals can fold before creating any arithmetic nodes. A link
// takes precedence over the authored fallback value.
struct ScalarSocket {
    float value{};
    std::optional<scene::OutputRef> link{};
    [[nodiscard]] bool is(float v) const noexcept { return !link && value == v; }
};

[[nodiscard]] TypedOutput convert_output(
    scene::ShaderGraph &graph, TypedOutput src, scene::SocketType target_type,
    std::string_view tag);

// One sequence per graph keeps labels deterministic across cooperating
// builders. Each operation appends nodes without choosing a material root.
class ValueBuilder {
    std::uint64_t helper_seq{};

public:
    scene::ShaderGraph &graph;

    explicit ValueBuilder(scene::ShaderGraph &destination) noexcept : graph{destination} {}
    ValueBuilder(const ValueBuilder &) = delete;
    ValueBuilder &operator=(const ValueBuilder &) = delete;

    [[nodiscard]] Signal cast(const char *type, std::string input, const Signal &value,
                              std::string output);
    [[nodiscard]] Signal as_color(const Signal &value);
    [[nodiscard]] Signal as_vector(const Signal &value);
    [[nodiscard]] Signal math(std::string op, const Signal &a, const Signal &b = 0.f);
    [[nodiscard]] Signal blend(std::string op, const Signal &a, const Signal &b,
                               const Signal &factor = 1.f, std::optional<bool> clamp = {});
    [[nodiscard]] Signal transformed(const Signal &direction, const Mat4f &matrix);

    [[nodiscard]] std::string unique_name(std::string_view base);
    void bind_scalar(scene::NodeId id, std::string_view socket, const ScalarSocket &value);

    [[nodiscard]] scene::OutputRef math(
        std::string_view tag, std::string_view operation,
        std::optional<scene::OutputRef> a, float fallback_a,
        std::optional<scene::OutputRef> b, float fallback_b,
        bool clamp_result = false);

    [[nodiscard]] scene::OutputRef vector_math(
        std::string_view tag, std::string_view operation,
        std::optional<scene::OutputRef> a, Vec3f fallback_a,
        std::optional<scene::OutputRef> b, Vec3f fallback_b,
        std::optional<scene::OutputRef> c = std::nullopt, Vec3f fallback_c = {},
        std::optional<scene::OutputRef> scale = std::nullopt, float fallback_scale = 1.0f);

    [[nodiscard]] scene::OutputRef uv_vector(
        std::string_view tag, std::string_view attribute = {});
    [[nodiscard]] scene::OutputRef transform_uv(
        std::string_view tag, scene::OutputRef uv, Vec2f translation, Vec2f scale,
        float rotation_degrees);

    [[nodiscard]] TypedOutput texture_rgb(
        TypedOutput src, Vec3f scale, Vec3f bias, bool signed_normal);
    [[nodiscard]] TypedOutput texture_channel(
        scene::OutputRef src, float scale, float bias);
};

} // namespace psycles::compiler::graph
