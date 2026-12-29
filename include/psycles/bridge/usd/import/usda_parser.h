#pragma once

#include <psycles/core/math.h>
#include <psycles/bridge/usd/import/space.h>

#include <cstdint>
#include <filesystem>
#include <map>
#include <optional>
#include <string>
#include <string_view>
#include <variant>
#include <vector>

namespace psycles::adapter::usd {

struct UsdaAssetPath {
    std::string path;
};

struct UsdaQuat {
    float real{1.0f};
    float i{0.0f};
    float j{0.0f};
    float k{0.0f};
};

using UsdaScalarValue = std::variant<
    bool,
    std::int64_t,
    double,
    std::string,
    UsdaAssetPath,
    Vec2f,
    Vec3f,
    Vec4f,
    UsdaQuat,
    Mat4f>;

using UsdaArrayValue = std::variant<
    std::vector<std::int64_t>,
    std::vector<double>,
    std::vector<std::string>,
    std::vector<Vec2f>,
    std::vector<Vec3f>,
    std::vector<Vec4f>,
    std::vector<UsdaQuat>,
    std::vector<Mat4f>>;

struct UsdaProperty {
    std::string name;
    std::string type_name;
    bool is_relationship{false};
    std::optional<UsdaScalarValue> scalar;
    std::optional<UsdaArrayValue> array;
    std::vector<std::string> targets;
    std::map<std::string, UsdaScalarValue, std::less<>> metadata;
};

struct UsdaPrim {
    std::string name;
    std::string path;
    std::string type_name;
    std::string specifier{"def"};
    std::map<std::string, UsdaProperty, std::less<>> properties;
    std::map<std::string, UsdaScalarValue, std::less<>> metadata;
    std::vector<std::string> api_schemas;
    std::vector<UsdaPrim> children;

    [[nodiscard]] const UsdaProperty *find_property(
        std::string_view prop_name) const noexcept;
};

struct UsdaStage {
    UsdStageSpace space{};
    std::string default_prim;
    std::vector<UsdaPrim> root_prims;

    [[nodiscard]] const UsdaPrim *find_prim(
        std::string_view prim_path) const noexcept;
};

struct UsdaParseResult {
    std::optional<UsdaStage> stage;
    std::vector<std::string> diagnostics;

    [[nodiscard]] bool ok() const noexcept {
        return stage.has_value() && diagnostics.empty();
    }
};

[[nodiscard]] UsdaParseResult parse_usda(std::string_view text);
[[nodiscard]] UsdaParseResult parse_usda_file(const std::filesystem::path &path);

}// namespace psycles::adapter::usd
