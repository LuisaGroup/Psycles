#pragma once

#include "reader.h"
#include <psycles/bridge/smaray/scene_loader.h>

#include <cmath>
#include <functional>
#include <utility>
#include <variant>

namespace psycles::adapter::smaray::detail {

using namespace scene;
using Parameter = std::variant<std::monostate, std::int32_t, float, Vec4f, std::string>;

struct Link {
    std::string node;
    std::string output;
};

struct Node {
    std::string type;
    std::map<std::string, Parameter, std::less<>> parameters;
    std::map<std::string, Link, std::less<>> inputs;
};

struct Graph {
    std::string root;
    std::map<std::string, Node, std::less<>> nodes;
};

struct Texture {
    std::uint32_t format{};
    std::uint32_t width{};
    std::uint32_t height{};
    bool loaded{};
    std::uint32_t mips{};
    std::uint64_t start{};
    std::uint64_t size{};
};

struct Import {
    Reader r;
    const SmarayLoadOptions &options;
    SmarayLoadResult &result;
    SmarayLoadStats &stats;
    SceneDelta delta;
    std::map<std::string, CameraId, std::less<>> cameras;
    std::map<std::string, MaterialId, std::less<>> materials;
    std::map<std::string, Graph, std::less<>> graphs;
    std::map<std::string, Texture, std::less<>> textures;
    std::set<std::string, std::less<>> recovered_textures;
    struct Dome {
        LightDesc light;
        std::string path;
        Vec4f fallback;
        Vec3f direction;
        Vec3f up;
    };
    std::optional<Dome> dome;
    std::map<std::pair<std::string, std::array<float, 4>>, ImageId> images;
    std::set<std::string, std::less<>> hidden;
    std::map<std::string, std::pair<std::size_t, std::string>, std::less<>> warnings;
    std::uint64_t instance_count{};
    // SMS stores the camera list after geometry. Command indices, unlike
    // references to SceneDelta entries, survive vector growth while parsing.
    std::vector<std::function<void(const CameraDesc &)>> pending_subdivision;

    Import(const std::filesystem::path &file, const SmarayLoadOptions &opts, SmarayLoadResult &out)
        : r{file}, options{opts}, result{out}, stats{out.stats} {}

    MaterialId material(const std::string &name) {
        return materials.try_emplace(name, MaterialId{materials.size() + 1u}).first->second;
    }

    // Aggregate repeated limitations, preserving a concrete example of each.
    void warn(std::string key, const std::string &name) {
        auto &[n, first] = warnings[std::move(key)];
        if (!n++) { first = name; }
    }

    [[nodiscard]] Vec3f vec3() {
        const auto v = r.scalar<Vec4f>();
        return {v.x, v.y, v.z};
    }

    [[nodiscard]] static Vec3f to_z_up(Vec3f v, float scale = 1.f) {
        return {scale * v.x, -scale * v.z, scale * v.y};
    }

    static void column(Mat4f &m, unsigned index, Vec3f v) {
        m.elements[index * 4u] = v.x;
        m.elements[index * 4u + 1u] = v.y;
        m.elements[index * 4u + 2u] = v.z;
    }

    void read_mesh(GeometryId id);
    void read_curves(GeometryId id);
    void read_camera(CameraId id);
    void read_light(LightId id);
    Graph read_graph();
    void read_scene();
    void build_materials();
    [[nodiscard]] ImageId image(const std::string &pattern, Vec4f fallback);
};

} // namespace psycles::adapter::smaray::detail
