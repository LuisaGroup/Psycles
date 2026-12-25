#pragma once

#include <psycles/compiler/svm/types.h>

#include <compare>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace psycles::compiler::svm {

// Symbolic counterpart of Cycles 5.2.1 AttributeRequest. Keeping requests
// symbolic is required: an out-of-band geometry dependency must not consume a
// ShaderManager named-attribute id before SVM bytecode compilation would.
struct AttributeRequest {
  AttributeStandard standard{ATTR_STD_NONE};
  std::string name;

  auto operator<=>(const AttributeRequest &) const = default;
};

// A named tangent uses the same final component as its standard counterpart.
// The layer is borrowed and can itself contain dots.
struct TangentAttribute {
  std::string_view layer{};
  bool undisplaced{};
  bool sign{};

  [[nodiscard]] AttributeStandard standard() const noexcept;
  [[nodiscard]] std::string name() const;
  [[nodiscard]] static std::optional<TangentAttribute>
  parse(std::string_view name) noexcept;
};

// Set semantics and add/add_standard transitions match Cycles'
// AttributeRequestSet. First-insertion order is part of the scene image:
// Geometry::needed_attributes and GeometryManager append/pack requests in
// exactly this order.
class AttributeRequestSet final {
private:
  std::vector<AttributeRequest> _requests;

public:
  void add(std::string_view name);
  void add(AttributeStandard standard);
  void add_tangent(TangentAttribute tangent);
  void add_standard(std::string_view name);

  [[nodiscard]] std::span<const AttributeRequest> requests() const noexcept {
    return _requests;
  }
};

[[nodiscard]] std::string_view
attribute_standard_name(AttributeStandard standard) noexcept;
[[nodiscard]] AttributeStandard
attribute_standard_from_name(std::string_view name) noexcept;

} // namespace psycles::compiler::svm
