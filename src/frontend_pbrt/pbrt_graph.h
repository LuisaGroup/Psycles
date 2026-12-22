#pragma once

#include "pbrt_import.h"
#include <psycles/compiler/core_nodes.h>
#include <psycles/compiler/ocio_node.h>

namespace psycles::frontend_pbrt::detail {

namespace nt = compiler::node_type;
using Literal = SocketValue;
struct Signal {
    std::variant<Literal,OutputRef> source;
    Signal(Literal v) : source(std::move(v)) {}
    Signal(float v) : Signal(Literal::floating(v)) {}
    Signal(Vec3f v) : Signal(Literal::color(v)) {}
    Signal(OutputRef ref) : source(std::move(ref)) {}
    Signal(NodeId id, std::string socket) : Signal(OutputRef{id,std::move(socket)}) {}
    [[nodiscard]] bool constant(float v) const {
        const auto *lit = std::get_if<Literal>(&source);
        const auto *value = lit ? std::get_if<float>(&lit->value) : nullptr;
        return value && *value == v;
    }
    [[nodiscard]] std::optional<float> number() const {
        const auto *lit = std::get_if<Literal>(&source);
        if (lit) { if (auto *x = std::get_if<float>(&lit->value)) { return *x; } }
        return {};
    }
};
struct Graph {
    Import &job;
    ShaderGraph &g;
    void input(NodeId id, const std::string &name, const Signal &v) {
        const auto *literal = std::get_if<Literal>(&v.source);
        if (!(literal ? g.set_input(id,name,*literal) : g.connect(std::get<OutputRef>(v.source),id,name))) {
            job.fail("cannot bind shader input " + name);
        }
    }
    void property(NodeId id, const std::string &key, Literal v) {
        if (!g.set_property(id,key,std::move(v))) { job.fail("cannot bind property " + key); }
    }
    Signal cast(const char *type, const std::string &in, Signal a, const std::string &out) {
        const auto id = g.add_node(type);
        input(id,in,a);
        return {id,out};
    }
    Signal light_color(io::LinearLightSpace space, Signal sample) {
        const auto id=g.add_node(nt::source_illuminant,"Source illuminant");
        property(id,"Space",Literal::unsigned_integer(static_cast<std::uint64_t>(space)));
        input(id,"Color",sample);
        return {id,"Color"};
    }
    Signal light_color(ImageId image, Signal sample) {
        return light_color(job.light_space(image),sample);
    }
    Signal as_color(Signal f) {
        if (auto x=f.number()) { return gray(*x); }
        return cast(nt::scalar_to_color,"Value",f,"Color");
    }
    Signal as_vector(Signal c) {
        const auto *l = std::get_if<Literal>(&c.source);
        if (l) { return Literal::vector(std::get<Vec3f>(l->value)); }
        return cast(nt::color_to_vector,"Color",c,"Vector");
    }
    Signal math(std::string op, Signal a, Signal b=0.f) {
        const auto id=g.add_node(nt::math);
        property(id,"Operation",Literal::string(std::move(op)));
        input(id,"A",a);
        input(id,"B",b);
        return {id,"Value"};
    }
    Signal blend(std::string op, Signal a, Signal b, Signal fac=1.f) {
        const auto id = g.add_node(nt::mix_color);
        property(id,"BlendMode",Literal::string(std::move(op)));
        property(id,"ClampFactor",Literal::boolean(false));
        input(id,"A",a); input(id,"B",b); input(id,"Factor",fac);
        return {id,"Color"};
    }
    Signal transformed(Signal direction, const Mat4f &m) {
        if (m == Mat4f{}) { return direction; }
        const auto combined = g.add_node(nt::combine_xyz);
        const auto &e = m.elements;
        for (unsigned i=0;i<3;++i) {
            const auto dp = g.add_node(nt::vector_math);
            property(dp,"Operation",Literal::string("DOT_PRODUCT"));
            input(dp,"A",direction);
            input(dp,"B",Literal::vector({e[i],e[4u+i],e[8u+i]}));
            Signal component{dp,"Value"};
            if (e[12u+i] != 0.f) { component=math("ADD",component,e[12u+i]); }
            input(combined,std::string(1,char('X'+i)),component);
        }
        return {combined,"Vector"};
    }
    OutputRef add(OutputRef a, OutputRef b) {
        const auto id=g.add_node(nt::add_closure);
        input(id,"A",a); input(id,"B",b);
        return {id,"Closure"};
    }
    OutputRef mix(OutputRef a, OutputRef b, Signal amount) {
        const auto id=g.add_node(nt::mix_closure);
        input(id,"A",a); input(id,"B",b); input(id,"Factor",amount);
        return {id,"Closure"};
    }
};

} // namespace psycles::frontend_pbrt::detail
