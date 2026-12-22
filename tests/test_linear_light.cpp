// SPDX-License-Identifier: Apache-2.0
#include <psycles/io/linear_light.h>
#include <array>
#include <cmath>
#include <cstdio>
#include <stdexcept>
using namespace psycles;
using Space = io::LinearLightSpace;
void require(bool x) { if (!x) { throw std::logic_error("light colour conversion"); } }
int main(int argc, char **argv) {
    const auto ap0=io::linear_light_space({.7347f,.2653f,0.f,1.f,.0001f,-.077f,.32168f,.33767f});
    require(ap0==Space::aces2065_1);
    require(io::linear_light_space({.64f,.33f,.3f,.6f,.15f,.06f,.3127f,.329f})==Space::rec709);
    require(!io::linear_light_space({}));
    require(io::linear_light_matrix(Space::rec709)==Mat4f{});
    for (const auto s : {Space::aces2065_1,Space::display_p3,Space::rec2020}) {
        const auto &m=io::linear_light_matrix(s);
        const auto l=io::linear_light_luminance(s);
        const auto w=io::evaluate_color_matrix(m,{1.f,1.f,1.f});
        const auto r=s==Space::aces2065_1 ? 1.04710302f : 1.f;
        const auto b=s==Space::aces2065_1 ? .91531829f : 1.f;
        require(std::abs(w.x-r)<2.e-6f && std::abs(w.z-b)<2.e-6f);
        const auto g=io::evaluate_color_matrix(m,{0.f,16.f,0.f});
        require(g.x<0.f && g.y>16.f && g.z<0.f);
        for (unsigned j=0;j<4096;++j) {
            const Vec3f c{float(j%17)-.1f,float(j%13)*.3f,float(j%11)*2128.f};
            const Vec3f out=io::evaluate_color_matrix(m,c);
            const float y=.21263901f*out.x+.71516868f*out.y+.07219232f*out.z;
            const float error=y-(l.x*c.x+l.y*c.y+l.z*c.z);
            require(std::abs(error)<1.e-5f+2.e-7f*std::abs(c.z));
        }
    }
    std::string error;
    if (argc==2 && io::linear_light_uses_ocio()) {
        const auto m=io::ocio_config_matrix(argv[1],"linear","affine",error);
        if (!m) { std::fprintf(stderr,"%s\n",error.c_str()); }
        require(m.has_value());
        require(io::evaluate_color_matrix(*m,{1,2,4})==Vec3f{2.5f,6.f,16.f});
        require(!io::ocio_config_matrix(argv[1],"linear","curve",error));
        require(error.find("non-matrix")!=std::string::npos);
        require(!io::ocio_config_matrix(argv[1],"linear","usesAlpha",error));
        require(error.find("alpha")!=std::string::npos);
    }
    std::printf("light transforms passed, OCIO=%d\n",int(io::linear_light_uses_ocio()));
}
