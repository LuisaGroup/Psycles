#pragma once

#include <psycles/frontend_pbrt/pbrt_scene_loader.h>

#include <psycles/io/linear_light.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <compare>
#include <memory>
#include <numbers>
#include <set>
#include <stdexcept>
#include <string_view>
#include <tuple>
#include <utility>

namespace psycles::frontend_pbrt::detail {

using namespace contract;
namespace fs = std::filesystem;
inline constexpr float pi = std::numbers::pi_v<float>;
inline float rad(float x) noexcept { return x * (pi / 180.f); }
inline Vec3f gray(float x) noexcept { return {x,x,x}; }
inline Vec3f operator+(Vec3f a, Vec3f b) noexcept { return {a.x+b.x, a.y+b.y, a.z+b.z}; }
inline Vec3f operator-(Vec3f a, Vec3f b) noexcept { return {a.x-b.x, a.y-b.y, a.z-b.z}; }
inline Vec3f operator*(Vec3f a, Vec3f b) noexcept { return {a.x*b.x, a.y*b.y, a.z*b.z}; }
inline Vec3f operator*(Vec3f a, float b) noexcept { return a * gray(b); }
inline float dot(Vec3f a, Vec3f b) noexcept { return a.x*b.x + a.y*b.y + a.z*b.z; }
inline Vec3f cross(Vec3f a, Vec3f b) noexcept {
    return {a.y*b.z - b.y*a.z, a.z*b.x - b.z*a.x, a.x*b.y - b.x*a.y};
}
inline Vec3f unit(Vec3f v) {
    const float d = std::sqrt(dot(v,v));
    if (!(d > 0.f && std::isfinite(d))) { throw std::runtime_error("zero or invalid direction"); }
    return v * (1.f / d);
}
inline Vec3f column(const Mat4f &m, unsigned i) noexcept {
    const float *e = m.elements.data() + 4u*i;
    return {e[0],e[1],e[2]};
}
inline Mat4f frame(Vec3f x, Vec3f y, Vec3f z, Vec3f p = {}) noexcept {
    return {{x.x,x.y,x.z,0.f, y.x,y.y,y.z,0.f, z.x,z.y,z.z,0.f, p.x,p.y,p.z,1.f}};
}
inline Vec3f vector(const Mat4f &m, Vec3f v) noexcept {
    return column(m,0)*v.x + column(m,1)*v.y + column(m,2)*v.z;
}
inline Vec3f point(const Mat4f &m, Vec3f v) noexcept { return vector(m,v) + column(m,3); }
inline Mat4f operator*(const Mat4f &a, const Mat4f &b) noexcept {
    return frame(vector(a,column(b,0)), vector(a,column(b,1)), vector(a,column(b,2)), point(a,column(b,3)));
}
inline Mat4f inverse(const Mat4f &m) {
    const auto x = column(m,0), y = column(m,1), z = column(m,2);
    const float det = dot(x,cross(y,z));
    if (det == 0.f || !std::isfinite(1.f/det)) { throw std::runtime_error("singular transform"); }
    const auto a = cross(y,z)*(1.f/det), b = cross(z,x)*(1.f/det), c = cross(x,y)*(1.f/det);
    const auto t = column(m,3)*-1.f;
    return frame({a.x,b.x,c.x},{a.y,b.y,c.y},{a.z,b.z,c.z},{dot(a,t),dot(b,t),dot(c,t)});
}

struct Transform {
    Mat4f start{}, end{};
    [[nodiscard]] bool animated() const noexcept { return start != end; }
    [[nodiscard]] Transform inverted() const { return {inverse(start),inverse(end)}; }
    [[nodiscard]] Transform operator*(const Transform &b) const noexcept {
        return {start*b.start, end*b.end};
    }
    void apply(unsigned active, Mat4f m, bool replace = false) {
        if (active & 1u) { start = replace ? m : start*m; }
        if (active & 2u) { end = replace ? m : end*m; }
    }
};

struct Value {
    std::string type;
    std::vector<float> nums;
    std::vector<std::int32_t> indices;
    std::vector<std::string> strings;
    std::string space;
    mutable bool used{};
    bool inherited{};
    [[nodiscard]] std::string text() const {
        if (strings.size() != 1u) { throw std::runtime_error("expected one string for " + type); }
        return strings.front();
    }
    [[nodiscard]] float scalar() const {
        if (nums.size() == 1u) { return nums.front(); }
        if (indices.size() == 1u) { return float(indices.front()); }
        throw std::runtime_error("expected scalar for " + type);
    }
    [[nodiscard]] Vec3f triple() const {
        if (nums.size() != 3u) { throw std::runtime_error("expected triple for " + type); }
        return {nums[0],nums[1],nums[2]};
    }
};

struct Params {
    std::map<std::string, Value, std::less<>> values;
    [[nodiscard]] const Value *get(std::string_view key) const noexcept {
        const auto it = values.find(key);
        if (it == values.end()) { return nullptr; }
        it->second.used = true;
        return &it->second;
    }
    [[nodiscard]] const Value &need(std::string_view key) const {
        if (const auto *p = get(key)) { return *p; }
        throw std::runtime_error("required parameter '" + std::string(key) + "' absent");
    }
    [[nodiscard]] float number(std::string_view key, float fallback) const {
        if (const auto *p = get(key)) { return p->scalar(); }
        return fallback;
    }
    [[nodiscard]] bool flag(std::string_view key, bool fallback) const {
        if (const auto *p = get(key)) {
            const auto s = p->text();
            if (s == "true") { return true; }
            if (s == "false") { return false; }
            throw std::runtime_error("invalid boolean " + s);
        }
        return fallback;
    }
    [[nodiscard]] std::string text(std::string_view key, std::string fallback = {}) const {
        if (const auto *p = get(key)) { return p->text(); }
        return fallback;
    }
    [[nodiscard]] Vec3f vec(std::string_view key, Vec3f fallback = {}) const {
        if (const auto *p = get(key)) { return p->triple(); }
        return fallback;
    }
};

struct Entity {
    std::string type;
    Params params;
    Transform transform;
    std::string origin;
    std::string color_space{"srgb"};
};
struct State {
    Transform transform;
    unsigned active{3u};
    bool reverse{};
    std::string material, inside, outside, color_space{"srgb"};
    unsigned emitter{};
    std::map<std::string, Params, std::less<>> attributes;
};
struct Placement { GeometryId geometry; Transform transform; };
struct Binding {
    std::string material;
    unsigned emitter{};
    std::string inside, outside;
    std::string alpha;
    float opacity{1.f};
    auto operator<=>(const Binding &) const = default;
};
struct Import {
    fs::path directory;
    PbrtLoadOptions options;
    PbrtLoadResult result;
    SceneSnapshot scene;
    std::string location;
    std::set<fs::path> dependencies, visiting;
    std::set<std::string, std::less<>> warnings, approximations;
    std::map<std::string, Entity, std::less<>> materials, textures, media;
    std::vector<Entity> emitters{Entity{}}, lights;
    std::map<std::string, std::vector<Placement>, std::less<>> objects;
    std::vector<std::pair<std::string,Transform>> uses;
    std::map<Binding, MaterialId> bindings;
    std::set<std::string, std::less<>> material_refs, medium_refs, texture_refs;
    std::map<std::string, ImageId, std::less<>> image_cache;
    std::map<fs::path,std::uint32_t> measured_offsets;
    std::shared_ptr<std::vector<float>> measured_tables;
    std::map<std::string, Transform, std::less<>> coordinates;
    Entity camera{"perspective"}, film{"rgb"}, filter{"gaussian"}, sampler{"zsobol"}, integrator{"volpath"};
    std::string camera_medium;
    float start_time{}, end_time{1.f};
    State state;
    std::vector<std::pair<char,State>> stack;
    std::string object;
    bool world{};
    bool regularize{};
    std::uint64_t next_geometry{1u};
    std::optional<GeometryId> last_curves;
    std::string last_curve_object;
    Transform last_curve_transform;
    bool last_curve_reverse{};

    void warn(const std::string &s);
    void approximate(const std::string &s);
    void check(const Params &p, std::string_view kind);
    [[noreturn]] void fail(const std::string &s) const { throw std::runtime_error(s); }
    [[nodiscard]] fs::path resolve(const std::string &name) const;
    void depend(const fs::path &path);
    void parse(const fs::path &path);
    void finish();
    void shape(const std::string &type, const Params &params);
    void place(GeometryId id);
    void instantiate(const Placement &placement);
    void build_camera();
    void build_lights();
    void build_materials();
    [[nodiscard]] Transform build_media(TriangleMeshDesc &mesh, const Binding &binding, const Transform &transform);
    std::map<fs::path,bool> alpha_cache;
    // Radiance primaries describe the consumer, not the storage format.
    std::map<ImageId,io::LinearLightSpace> light_spaces;
    io::LinearLightSpace light_space(ImageId id) const {
        const auto i=light_spaces.find(id);
        return i==light_spaces.end()?io::LinearLightSpace::rec709:i->second;
    }
    std::set<std::string, std::less<>> thermal_media;
    std::set<std::string, std::less<>> emissive_media;
    [[nodiscard]] float dispersion(const Value &v);
    [[nodiscard]] Vec3f color(const Value &v, bool illuminant = false);
    [[nodiscard]] Vec3f portal_texel(const Value &v);
    [[nodiscard]] Vec3f rgb(Vec3f c, std::string_view space);
    [[nodiscard]] ImageId image(const std::string &file, ImageColorSpace encoding,
                                ImageAlphaType alpha = ImageAlphaType::channel_packed);
};
[[nodiscard]] std::string read_file(const fs::path &path);
[[nodiscard]] TriangleMeshDesc read_ply(const fs::path &path, bool &quads);
void displace(Import &job,TriangleMeshDesc &m,const std::string &texture,float length);
std::size_t loop_subdivide(TriangleMeshDesc &m,unsigned levels);
[[nodiscard]] Vec2f equal_area_coordinates(Vec3f d);

} // namespace psycles::frontend_pbrt::detail
