#pragma once

#include "import.h"
#include <psycles/compiler/graph/core_nodes.h>
#include <psycles/compiler/graph/values.h>

namespace psycles::adapter::pbrt::detail {

namespace nt = compiler::node_type;
using Literal = SocketValue;
using compiler::graph::Signal;

struct Graph : compiler::graph::ValueBuilder {
    Import &job;
    Graph(Import &job, ShaderGraph &destination) : ValueBuilder{destination}, job{job} {}

    void input(NodeId id, const std::string &name, const Signal &v) {
        if (!v.bind(graph, id, name)) {
            job.fail("cannot bind shader input " + name);
        }
    }
    void property(NodeId id, const std::string &key, Literal v) {
        if (!graph.set_property(id,key,std::move(v))) { job.fail("cannot bind property " + key); }
    }
    Signal light_color(io::LinearLightSpace space, Signal sample) {
        const auto id=graph.add_node(nt::source_illuminant,"Source illuminant");
        property(id,"Space",Literal::unsigned_integer(static_cast<std::uint64_t>(space)));
        input(id,"Color",sample);
        return {id,"Color"};
    }
    // PBRT reconstructs an RGB illuminant in the colour space at the
    // declaration. Preserve that triplet until the wavelength lookup, just
    // as for an image light. A matrix conversion alone changes the spectrum.
    Signal emission_color(const Value &value) {
        if (value.type!="rgb") { return job.color(value,true); }
        const auto space = [&]() -> io::LinearLightSpace {
            const auto &s=value.space;
            if (s.empty() || s=="srgb") { return io::LinearLightSpace::rec709; }
            if (s=="rec2020") { return io::LinearLightSpace::rec2020; }
            if (s=="display-p3" || s=="dci-p3") { return io::LinearLightSpace::display_p3; }
            if (s=="aces2065-1") { return io::LinearLightSpace::aces2065_1; }
            job.fail("unsupported ColorSpace " + s);
        }();
        return light_color(space,value.triple());
    }
    Signal light_color(ImageId image, Signal sample) {
        return light_color(job.light_space(image),sample);
    }
    OutputRef add(OutputRef a, OutputRef b) {
        const auto id=graph.add_node(nt::add_closure);
        input(id,"A",a); input(id,"B",b);
        return {id,"Closure"};
    }
    OutputRef mix(OutputRef a, OutputRef b, Signal amount) {
        const auto id=graph.add_node(nt::mix_closure);
        input(id,"A",a); input(id,"B",b); input(id,"Factor",amount);
        return {id,"Closure"};
    }
};

} // namespace psycles::adapter::pbrt::detail
