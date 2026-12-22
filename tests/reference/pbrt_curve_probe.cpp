// SPDX-License-Identifier: Apache-2.0
// Link only to the pinned CPU reference. The straight cubic uses the same
// endpoints, signed transverse offsets and eye as test_luisa_curve_round.
#include <pbrt/pbrt.h>
#include <pbrt/options.h>
#include <pbrt/shapes.h>
#include <cmath>
#include <iostream>

int main() {
    using namespace pbrt;
    PBRTOptions options;
    Options=&options;
    const Transform identity;
    const Point3f cp[]={{-1,0,2},{-1.f/3,0,2},{1.f/3,0,2},{1,0,2}};
    bool pass=true;
    std::cout<<"type,h,t,u,observed_h,ny,nz\n";
    for (auto type:{CurveType::Flat,CurveType::Cylinder}) {
        const CurveCommon common(pstd::span<const Point3f>(cp,4),.4f,.4f,type,{},
                                 &identity,&identity,false);
        const Curve shape(&common,0.f,1.f);
        const bool angular=type==CurveType::Cylinder;
        for (float h:{-.99f,-.6f,-.125f,0.f,.125f,.6f,.99f}) {
            const Ray ray(Point3f(0,.2f*h,0),Vector3f(0,0,1));
            const auto hit=shape.Intersect(ray,10.f);
            if (!hit) { std::cerr<<"miss at "<<h<<"\n"; pass=false; continue; }
            const auto &si=hit->intr;
            const auto n=FaceForward(si.shading.n,-ray.d);
            const float phi=angular ? 1.5707963267948966f*h : 0.f;
            const float signed_v=2.f*si.uv.y-1.f;
            std::cout<<(angular ? "cylindrical":"flat")<<','<<h<<','<<hit->tHit
                     <<','<<si.uv.x<<','<<signed_v<<','<<n.y<<','<<n.z<<'\n';
            pass&=std::abs(hit->tHit-2.f)<2.e-6f && std::abs(si.uv.x-.5f)<2.e-5f &&
                  std::abs(signed_v-h)<1.e-5f && std::abs(n.x)<1.e-5f &&
                  std::abs(n.y+std::sin(phi))<1.e-4f && std::abs(n.z+std::cos(phi))<1.e-4f;
        }
    }
    return pass ? 0:1;
}
