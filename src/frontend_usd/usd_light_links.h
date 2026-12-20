#pragma once

#include <psycles/contract/scene.h>

#include <pxr/usd/usd/collectionAPI.h>
#include <pxr/usd/usd/primRange.h>
#include <pxr/usd/usdGeom/primvarsAPI.h>
#include <pxr/usd/usdLux/lightAPI.h>

#include <algorithm>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <unordered_map>
#include <vector>

namespace psycles::frontend_usd::detail {

// Imageable visibility is a pruning rule. These primvars are ray filters
// on an already visible prim. Inherited opinions must be constant primvars.
struct RayOpinions {
    std::optional<bool> primary;
    std::uint32_t mask{contract::all_ray_visibility};

    [[nodiscard]] std::uint32_t resolved(bool default_primary = true) const {
        return primary.value_or(default_primary)
            ? mask : mask & ~contract::visibility_bit(contract::RayVisibility::camera);
    }
};

// One resolver per stage load and sample time, used on the importer thread.
// Key inherited opinions by composed path so each instance proxy sees its
// own ancestors. Cache parents only, keeping just ray visibility primvars.
class RayVisibilityResolver {
    using Opinions = std::vector<pxr::UsdGeomPrimvar>;
    std::unordered_map<pxr::SdfPath, Opinions, pxr::SdfPath::Hash> _parents;

    // Mirror UsdGeom's primvar inheritance rule only for our two namespaces.
    // Filtering the names before resolving values avoids examining all the UV,
    // colour and custom primvars of every leaf mesh.
    [[nodiscard]] static Opinions composed(const pxr::UsdPrim &prim,
                                           const Opinions &parent, bool leaf) {
        auto result = parent;
        for (const auto &prop : prim.GetAuthoredProperties([](const pxr::TfToken &token) {
                 const auto &name = token.GetString();
                 return name.starts_with("primvars:glimpse:visibility:") ||
                        name.starts_with("primvars:ri:attributes:visibility:") ||
                        name == "primvars:doNotCastShadows" ||
                        name == "primvars:invisibleToSecondaryRays";
             })) {
            pxr::UsdGeomPrimvar pv(prop.As<pxr::UsdAttribute>());
            if (!pv || !pv.HasAuthoredValue()) { continue; }
            // A non-constant opinion applies locally and masks any constant
            // opinion further up the tree for all its descendants.
            std::erase_if(result, [&](const auto &x) { return x.GetName() == pv.GetName(); });
            if (leaf || pv.GetInterpolation() == pxr::UsdGeomTokens->constant) {
                result.emplace_back(std::move(pv));
            }
        }
        return result;
    }

    [[nodiscard]] const Opinions &inherited(const pxr::UsdPrim &prim) {
        static const Opinions empty;
        if (!prim || prim.IsPseudoRoot()) { return empty; }
        const auto path = prim.GetPath();
        if (auto it = _parents.find(path); it != _parents.end()) { return it->second; }
        auto values = composed(prim, inherited(prim.GetParent()), false);
        return _parents.emplace(path, std::move(values)).first->second;
    }

public:
    template<typename Sample>
    [[nodiscard]] RayOpinions resolve(const Sample &sample, const pxr::UsdPrim &prim) {
        using Ray = contract::RayVisibility;
        RayOpinions out;
        std::optional<bool> ri_primary;
        for (const auto &pv : composed(prim, inherited(prim.GetParent()), true)) {
            const auto token = pv.GetPrimvarName();
            const auto &name = token.GetString();
            const auto attr = pv.GetAttr();
            bool value = true;
            if (attr.GetTypeName() == pxr::SdfValueTypeNames->Int) {
                int v = 1;
                if (!sample.attribute(attr, &v)) { continue; }
                value = v != 0;
            } else if (attr.GetTypeName() == pxr::SdfValueTypeNames->Float) {
                float v = 1.f;
                if (!sample.attribute(attr, &v)) { continue; }
                value = v != 0.f;
            } else if (attr.GetTypeName() != pxr::SdfValueTypeNames->Bool ||
                       !sample.attribute(attr, &value)) { continue; }
            if (name == "ri:attributes:visibility:camera") { ri_primary = value; }
            if (name == "glimpse:visibility:primary") { out.primary = value; }
            const auto exclude = [&](Ray flag) { out.mask &= ~contract::visibility_bit(flag); };
            if (name == "doNotCastShadows") {
                if (value) { exclude(Ray::shadow); }
                continue;
            }
            if (name == "invisibleToSecondaryRays") {
                if (value) {
                    exclude(Ray::diffuse);
                    exclude(Ray::glossy);
                    exclude(Ray::transmission);
                    exclude(Ray::volume_scatter);
                }
                continue;
            }
            if (value) { continue; }
            if (name == "glimpse:visibility:diffuse") { exclude(Ray::diffuse); }
            if (name == "glimpse:visibility:specular") { exclude(Ray::glossy); }
            if (name == "glimpse:visibility:transmission") { exclude(Ray::transmission); }
            if (name == "glimpse:visibility:volumetric") { exclude(Ray::volume_scatter); }
            // In RenderMan, transmission visibility controls shadows.
            if (name == "ri:attributes:visibility:transmission" ||
                name == "glimpse:visibility:shadow") { exclude(Ray::shadow); }
            if (name == "ri:attributes:visibility:indirect") {
                exclude(Ray::diffuse);
                exclude(Ray::glossy);
                exclude(Ray::transmission);
            }
        }
        if (ri_primary.has_value()) { out.primary = ri_primary; }
        return out;
    }
};

// Resolve membership on composed USD paths, including instance proxies, before
// static merges. Intern identical rows. The contract uses stable light IDs and
// contains no USD paths or implementation-specific light array indices.
class LightLinkResolver {
    using Links = contract::InstanceLightLinks;
    using Row = std::vector<unsigned char>;
    struct Rule {
        std::string path;
        bool shadow;
        pxr::UsdCollectionMembershipQuery membership;
    };
    std::vector<Rule> _rules;
    std::map<Row, std::uint32_t> _indices;
    std::vector<std::shared_ptr<Links>> _rows{nullptr};

public:
    explicit LightLinkResolver(const pxr::UsdStageRefPtr &stage) {
        for (const auto &prim : pxr::UsdPrimRange::Stage(stage, pxr::UsdTraverseInstanceProxies())) {
            if (!prim.HasAPI<pxr::UsdLuxLightAPI>()) { continue; }
            for (const bool shadow : {false, true}) {
                const auto c = pxr::UsdCollectionAPI::Get(
                    prim, pxr::TfToken(shadow ? "shadowLink" : "lightLink"));
                if (!c || (!c.GetIncludeRootAttr().HasAuthoredValue() &&
                           !c.GetIncludesRel().HasAuthoredTargets() &&
                           !c.GetExcludesRel().HasAuthoredTargets() &&
                           !c.GetMembershipExpressionAttr().HasAuthoredValue())) { continue; }
                _rules.push_back({prim.GetPath().GetString(), shadow, c.ComputeMembershipQuery()});
            }
        }
    }

    [[nodiscard]] bool empty() const noexcept { return _rules.empty(); }

    [[nodiscard]] std::uint32_t group(const pxr::SdfPath &path) {
        if (empty()) { return 0u; }
        Row row;
        row.reserve(_rules.size());
        bool excluded = false;
        for (const auto &rule : _rules) {
            const bool skip = !rule.membership.IsPathIncluded(path);
            excluded |= skip;
            row.push_back(static_cast<unsigned char>(skip));
        }
        if (!excluded) { return 0u; }
        auto [it, added] = _indices.try_emplace(
            std::move(row), static_cast<std::uint32_t>(_rows.size()));
        if (added) { _rows.push_back(std::make_shared<Links>()); }
        return it->second;
    }

    [[nodiscard]] std::uint32_t group(const std::string &path) {
        return empty() ? 0u : group(pxr::SdfPath(path));
    }
    [[nodiscard]] std::shared_ptr<const Links> links(std::uint32_t row) const {
        return _rows.at(row);
    }

    // Called once after the importer has chosen the lighting dome and assigned
    // IDs to all active emitters. Pruned and camera-only lamps have no row.
    template<typename LightIds>
    void bind(const LightIds &lights, const std::string &world) {
        for (const auto &[row, index] : _indices) {
            auto &dst = *_rows[index];
            for (std::size_t i = 0u; i < row.size(); ++i) {
                if (!row[i]) { continue; }
                const auto &rule = _rules[i];
                if (rule.path == world) {
                    (rule.shadow ? dst.exclude_world_shadow : dst.exclude_world) = true;
                } else if (const auto it = lights.find(rule.path); it != lights.end()) {
                    (rule.shadow ? dst.excluded_shadow_lights : dst.excluded_lights).push_back(it->second);
                }
            }
        }
    }
};

} // namespace psycles::frontend_usd::detail
