// PBRT CLI diagnostics. Each line is a standalone JSON record. Ids use the
// original shared contract, including shader roots and instance overrides.
#pragma once

#include <psycles/contract/scene.h>

#include <algorithm>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>

namespace psycles::examples::pbrt_audit {

inline std::string_view image_space_name(contract::ImageColorSpace space) {
    using contract::ImageColorSpace;
    switch (space) {
        case ImageColorSpace::data: return "data";
        case ImageColorSpace::linear: return "linear";
        case ImageColorSpace::srgb: return "srgb";
        case ImageColorSpace::acescg: return "acescg";
        case ImageColorSpace::srgb_linear_filter: return "srgb_linear_filter";
    }
    throw std::runtime_error("unknown image color space in PBRT binding report");
}

template<class Quote>
void bindings(const std::filesystem::path &path, const contract::SceneSnapshot &scene, Quote quote) {
    using namespace contract;
    std::ofstream out(path, std::ios::binary);
    if (!out) { throw std::runtime_error("cannot open binding report"); }
    out << std::setprecision(std::numeric_limits<float>::max_digits10) << std::boolalpha;
    auto array=[&](const auto &values,auto emit){
        out << '[';
        bool first=true;
        for (const auto &v:values) {
            if (!first) { out << ','; }
            first=false;
            emit(v);
        }
        out << ']';
    };
    auto id=[&](const auto &i){ out << i.value; };
    auto literal=[&](const SocketValue &s){
        out << "{\"type\":" << unsigned(s.type) << ",\"value\":";
        std::visit([&](const auto &v) {
            using T=std::decay_t<decltype(v)>;
            if constexpr (std::is_same_v<T,std::string>) { out << quote(v); }
            else if constexpr (std::is_same_v<T,Vec2f>) { out << '[' << v.x << ',' << v.y << ']'; }
            else if constexpr (std::is_same_v<T,Vec3f>) { out << '[' << v.x << ',' << v.y << ',' << v.z << ']'; }
            else if constexpr (std::is_same_v<T,Vec4f>) { out << '[' << v.x << ',' << v.y << ',' << v.z << ',' << v.w << ']'; }
            else if constexpr (std::is_same_v<T,Mat4f>) { array(v.elements,[&](float f){out << f;}); }
            else { out << v; }
        },s.value);
        out << '}';
    };
    auto socket=[&](const OutputRef &s){
        out << "{\"node\":" << s.node.value << ",\"socket\":" << quote(s.socket) << '}';
    };
    for (const auto &[key,m]:scene.materials) {
        out << "{\"kind\":\"material\",\"id\":" << key.value << ",\"name\":" << quote(m.name)
            << ",\"emission_sampling\":" << unsigned(m.emission_sampling)
            << ",\"dispersion_abbe\":" << m.dispersion_abbe << ",\"nodes\":";
        array(m.shader.nodes(),[&](const auto &n){
            out << "{\"id\":" << n.id.value << ",\"type\":" << quote(n.type)
                << ",\"label\":" << quote(n.label) << ",\"properties\":";
            array(n.properties,[&](const auto &p){
                out << '[' << quote(p.first) << ',';
                literal(p.second);
                out << ']';
            });
            out << ",\"inputs\":";
            array(n.inputs,[&](const auto &input){
                const auto &b=input.second;
                out << "{\"name\":" << quote(input.first);
                if (b.source) { out << ",\"link\":"; socket(*b.source); }
                if (b.value) { out << ",\"default\":"; literal(*b.value); }
                out << '}';
            });
            out << '}';
        });
        for (auto [domain,name] : {
               std::pair{ShaderDomain::surface,"surface"},
               std::pair{ShaderDomain::volume,"volume"},
               std::pair{ShaderDomain::surface_normal,"surface_normal"},
               std::pair{ShaderDomain::displacement,"displacement"}}) {
            if (const auto &root=m.shader.root(domain)) { out << ',' << quote(name) << ':'; socket(*root); }
        }
        out << "}\n";
    }
    for (const auto &[key,image]:scene.images) {
        out << "{\"kind\":\"image\",\"id\":" << key.value
            << ",\"source\":" << quote(image.source_path)
            << ",\"name\":" << quote(image.name) << ",\"space\":" << quote(image_space_name(image.color_space))
            << ",\"alpha\":" << unsigned(image.alpha_type)
            << ",\"row0_v0\":" << image.first_row_at_v_zero << ",\"missing\":" << image.load_failed
            << ",\"size\":[" << image.width << ',' << image.height << "]}\n";
    }
    auto slot_runs=[&](const auto &slots){
        // Homogeneous materials have an empty index stream, implying slot 0.
        out << '[';
        for (std::size_t i=0,j=0;i<slots.size();i=j) {
            j=i+1;
            while (j<slots.size() && slots[j]==slots[i]) { ++j; }
            if (i) { out << ','; }
            out << '[' << i << ',' << j << ',' << slots[i] << ']';
        }
        out << ']';
    };
    for (const auto &[key,mesh]:scene.geometries) {
        out << "{\"kind\":\"mesh\",\"id\":" << key.value << ",\"name\":" << quote(mesh.name)
            << ",\"triangles\":" << mesh.triangles.size() << ",\"positions\":" << mesh.positions.size()
            << ",\"materials\":";
        array(mesh.material_slots,id);
        out << ",\"slot_runs\":"; slot_runs(mesh.triangle_material_slots);
        out << ",\"uv\":" << mesh.uv.values.size() << ",\"uv_domain\":" << unsigned(mesh.uv.domain)
            << ",\"normals\":" << mesh.normals.values.size() << ",\"normal_domain\":" << unsigned(mesh.normals.domain)
            << ",\"named_vectors\":";
        array(mesh.float3_attributes,[&](const auto &attribute){
            out << '[' << quote(attribute.first) << ',' << unsigned(attribute.second.domain)
                << ',' << attribute.second.values.size() << ']';
        });
        if (!mesh.uv.values.empty()) {
            auto lo=mesh.uv.values.front(),hi=lo;
            for (auto p:mesh.uv.values) {
                lo.x=std::min(lo.x,p.x); lo.y=std::min(lo.y,p.y);
                hi.x=std::max(hi.x,p.x); hi.y=std::max(hi.y,p.y);
            }
            out << ",\"uv_bounds\":[" << lo.x << ',' << lo.y << ',' << hi.x << ',' << hi.y << ']';
        }
        out << "}\n";
    }
    for (const auto &[key,curves]:scene.curve_geometries) {
        out << "{\"kind\":\"curves\",\"id\":" << key.value << ",\"materials\":";
        array(curves.material_slots,id);
        out << ",\"slot_runs\":"; slot_runs(curves.curve_material_slots);
        out << "}\n";
    }
    for (const auto &[key,i]:scene.instances) {
        out << "{\"kind\":\"instance\",\"id\":" << key.value << ",\"name\":" << quote(i.name)
            << ",\"geometry\":" << i.geometry.value << ",\"overrides\":";
        array(i.material_overrides,id);
        out << ",\"transform\":";
        array(i.transform.elements,[&](float x){out << x;});
        out << ",\"visibility\":" << i.visibility_mask << "}\n";
    }
    out.flush();
    if (!out) { throw std::runtime_error("cannot write binding report"); }
}

} // namespace psycles::examples::pbrt_audit
