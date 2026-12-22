// SPDX-License-Identifier: Apache-2.0
// Independent PBRT-v4 Loop orientation and length oracle. Link with libpbrt.
#include <pbrt/pbrt.h>
#include <pbrt/util/buffercache.h>
#include <pbrt/util/loopsubdiv.h>
#include <pbrt/util/mesh.h>
#include <pbrt/util/transform.h>
#include <cstdio>
#include <vector>
#include <cmath>
using namespace pbrt;
static void scene(const char *tag,std::vector<int> tri,std::vector<Point3f> p) {
    Allocator alloc;
    Transform I;
    for (int reverse: {0,1}) {
        auto *mesh=LoopSubdivide(&I,reverse!=0,1,tri,p,alloc);
        int npos=0,nneg=0;
        for (int k=0; k<mesh->nTriangles; ++k) {
            auto v=mesh->vertexIndices+3*k;
            auto ng=Cross(mesh->p[v[1]]-mesh->p[v[0]],mesh->p[v[2]]-mesh->p[v[0]]);
            auto ns=mesh->n[v[0]]+mesh->n[v[1]]+mesh->n[v[2]];
            auto d=Dot(ns,ng);
            npos+=d>0;
            nneg+=d<0;
        }
        auto n=mesh->n[0];
        std::printf("%s reverse=%d P0=%.8g %.8g %.8g N0=%.9g %.9g %.9g length=%.9g positive=%d negative=%d\n",
          tag,reverse,mesh->p[0].x,mesh->p[0].y,mesh->p[0].z,n.x,n.y,n.z,Length(n),npos,nneg);
    }
}
int main(){
    InitBufferCaches();
    scene("open",{0,1,2},{{0,0,0},{1,0,0},{0,1,0}});
    scene("closed",{0,2,1,0,1,3,1,2,3,0,3,2},{{0,0,0},{1,0,0},{0,1,0},{0,0,1}});
    scene("open5",{0,1,2,0,2,3,0,3,4,0,4,5},{{0,0,0},{2,0,0},{1,1,0},{0,1,1},{-1,1,0},{-2,0,0}});
}
