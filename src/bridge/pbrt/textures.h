#pragma once

#include "graph.h"

namespace psycles::adapter::pbrt::detail {

struct Textures : Graph {
    std::map<std::string,Signal,std::less<>> values;
    std::set<std::string,std::less<>> stack;
    std::optional<Signal> uv,position_override;
    Signal world_position() {
        if (position_override) { return *position_override; }
        return cast(nt::point_to_vector,"Point",{graph.add_node(nt::geometry),"Position"},"Vector");
    }

    Textures(Import &job,ShaderGraph &graph) : Graph{job,graph} {}

    Signal parameter(const Params &params,const std::string &key,Signal fallback,bool spectrum);
    Signal scalar(const Params &p,const std::string &key,Signal fallback=0.f) {
        return parameter(p,key,fallback,false);
    }
    Signal spectrum(const Params &p,const std::string &key,Signal fallback=gray(1.f)) {
        return parameter(p,key,fallback,true);
    }
    Signal lookup(const std::string &name,bool spectrum);
    Signal image(const std::string &file,Signal coords,ImageColorSpace space,bool spectrum,
                 const std::string &wrap="repeat",const std::string &filter="bilinear",
                 bool illuminant=false);
    Signal mapped_uv(const Params &p={});
    Signal scaled(Signal a,Signal b,bool spectrum=true) {
        if (b.number() == 1.f) { return a; }
        if (spectrum) { return blend("MULTIPLY",a,as_color(b)); }
        if (a.number() && b.number()) { return *a.number() * *b.number(); }
        return math("MULTIPLY",a,b);
    }
private:
    Signal evaluate(const Entity &texture,bool spectrum);
};

} // namespace psycles::adapter::pbrt::detail
