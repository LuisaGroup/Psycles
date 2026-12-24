// SPDX-License-Identifier: Apache-2.0
#include "../src/render/volumes/volume_density_bounds.h"

#include <cstdio>
#include <stdexcept>

namespace {
using namespace psycles;
using namespace psycles::contract;
namespace db = psycles::luisa_backend::detail::density_bounds;
namespace nt = psycles::compiler::node_type;

void check(bool condition) {
    if (!condition) { throw std::logic_error("density support regression"); }
}
void check_bounds() {
    MaterialDesc m;
    auto &g = m.shader;
    const auto v = g.add_node(nt::volume_coefficients);
    const auto field = g.add_node(nt::attribute);
    check(g.set_property(field, "Attribute", SocketValue::string("density")));
    check(g.set_property(field, "Stochastic", SocketValue::boolean(false)));
    const auto scale = g.add_node(nt::math);
    check(g.set_property(scale, "Operation", SocketValue::string("MULTIPLY")));
    check(g.connect({field, "Fac"}, scale, "A"));
    check(g.set_input(scale, "B", SocketValue::floating(.5f)));
    const auto s = g.add_node(nt::scalar_to_color);
    check(g.connect({scale, "Value"}, s, "Value"));
    auto product = [&](float c, const char *socket) {
        const auto a = g.add_node(nt::mix_color);
        check(g.set_property(a, "BlendMode", SocketValue::string("MULTIPLY")));
        check(g.set_input(a, "A", SocketValue::color({c,c,c})));
        check(g.connect({s, "Color"}, a, "B"));
        check(g.set_input(a, "Factor", SocketValue::floating(1.f)));
        const auto b = g.add_node(nt::color_to_vector);
        check(g.connect({a,"Color"}, b, "Color"));
        check(g.connect({b, "Vector"}, v, socket));
        return a;
    };
    const auto a = product(10.f, "ScatterCoefficients");
    product(.5f, "AbsorptionCoefficients");
    g.set_root(ShaderDomain::volume, OutputRef{v,"Volume"});
    TriangleMeshDesc mesh;
    auto &grid = mesh.volume_grids.emplace_back();
    grid.format = VolumeGridFormat::dense_float32;
    grid.name = "density";
    grid.bounds_min = {-1,-1,-1};
    grid.bounds_max = {1,1,1};
    constexpr std::uint32_t dim[] = {513u,3u,1u,1u};
    grid.payload.resize(16u + 513u*3u*4u);
    std::memcpy(grid.payload.data(), dim, 16u);
    const float peak = 2.f;
    std::memcpy(grid.payload.data()+16u+4u*(513u+256u), &peak, sizeof(float));
    auto compute = [&] { return db::majorants(mesh,m, {-2,-2,-2},{2,2,2}, 8u); };
    const auto t = compute();
    check(t.size()==512u);
    check(t.front()==0 && t.back()==0);
    for (unsigned x : {3u,4u}) for (unsigned y : {3u,4u}) {
        const auto k = t[(4u*8u+y)*8u+x];
        check(k>=10.5f && k<10.501f);
    }
    check(g.set_property(v, "EmissionModel",SocketValue::string("PEAK_BLACKBODY")));
    check(g.set_input(v, "EmissionScale", SocketValue::floating(1.e6f)));
    check(t==compute());
    check(g.set_input(v, "EmissionCoefficients", SocketValue::vector({1,1,1})));
    check(compute().empty());
    check(g.set_input(v, "EmissionCoefficients", SocketValue::vector({0,0,0})));
    check(g.set_property(field,"Stochastic",SocketValue::boolean(true)));
    check(compute().empty());
    check(g.set_property(field,"Stochastic",SocketValue::boolean(false)));
    check(g.set_input(a,"A",SocketValue::color({1,2,3})));
    check(compute().empty());
    check(g.set_input(a,"A",SocketValue::color({10,10,10})));
    check(compute()==t);
    grid.payload.pop_back();
    check(compute().empty());
    for (unsigned n : {1u,3u,8u,197u,672u}) {
        const auto boxes=db::support(-5.,4.,-2.75,2.25,n,128u);
        for (unsigned i=0;i<200000u;++i) {
            double p = -5.+9.*(i+.5)/200000.;
            if (p < -2.75 || p > 2.25) continue;
            auto box=boxes[unsigned((p+5.)*128./9.)];
            const auto x=std::clamp((p+2.75)*n/5.-.5,0.,n-1.);
            check(box.start<=unsigned(std::floor(x)) && unsigned(std::ceil(x))<box.end);
        }
    }
}
}
int main() { check_bounds(); std::puts("Density support, extinction and rejection tests passed"); }
