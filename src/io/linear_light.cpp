// SPDX-License-Identifier: Apache-2.0
#include <psycles/io/linear_light.h>

#include <algorithm>
#include <cmath>
#include <memory>
#include <stdexcept>
#ifdef PSYCLES_WITH_OCIO
#include <OpenColorIO/OpenColorIO.h>
#endif

namespace psycles::io {
namespace {
using Space = LinearLightSpace;
struct Primaries {
    Space space;
    Chromaticities xy;
    Vec3f luma;
    std::array<double,9> matrix;
};

// inv(XYZ_from_Rec709) * XYZ_from_source. Each RGB-to-XYZ matrix is built
// from its xy primaries, scaled so unit RGB maps to the specified white at Y=1.
// A light and a white-balanced surface texture have different contracts.
constexpr Primaries lights[]{
    {Space::aces2065_1,
     {.7347f,.2653f,0.f,1.f,.0001f,-.077f,.32168f,.33767f},
     {.34396645f,.72816610f,-.07213255f},
     {2.55838545,-1.11947031,-.39181212, -.27798547,1.36601593,-.09348732,
      -.01717067,-.14852911,1.08101807}},
    {Space::display_p3,
     {.68f,.32f,.265f,.69f,.15f,.06f,.3127f,.329f},
     {.22897456f,.69173852f,.07928691f},
     {1.22494018,-.22494018,0., -.04205696,1.04205696,0.,
      -.01963756,-.07863605,1.09827360}},
    {Space::rec2020,
     {.708f,.292f,.170f,.797f,.131f,.046f,.3127f,.329f},
     {.26270021f,.67799807f,.05930172f},
     {1.66049100,-.58764114,-.07284986, -.12455047,1.13289990,-.00834942,
      -.01815076,-.10057890,1.11872966}},
    {Space::rec709,
     {.64f,.33f,.3f,.6f,.15f,.06f,.3127f,.329f},
     {.21263901f,.71516868f,.07219232f},
     {1.,0.,0.,0.,1.,0.,0.,0.,1.}}
};

#ifdef PSYCLES_WITH_OCIO
namespace OCIO = OCIO_NAMESPACE;
std::optional<Mat4f> matrix_from_processor(
    const OCIO::ConstProcessorRcPtr &processor, std::string &diagnostic) {
    if (processor->isDynamic()) {
        diagnostic="Dynamic OCIO properties cannot be frozen into a colour matrix";
        return {};
    }
    const auto ops=processor->getOptimizedProcessor(OCIO::OPTIMIZATION_LOSSLESS)
                         ->createGroupTransform();
    Mat4f result;
    for (int step=0; step<ops->getNumTransforms(); ++step) {
        const auto op=std::dynamic_pointer_cast<const OCIO::MatrixTransform>(
            ops->getTransform(step));
        if (!op || op->getDirection()!=OCIO::TRANSFORM_DIR_FORWARD) {
            diagnostic="The OCIO transform contains a non-matrix or unresolved inverse operation";
            return {};
        }
        double a[16], b[4];
        op->getMatrix(a);
        op->getOffset(b);
        if (a[3]!=0. || a[7]!=0. || a[11]!=0. || a[12]!=0. || a[13]!=0. ||
            a[14]!=0. || a[15]!=1. || b[3]!=0.) {
            diagnostic="The OCIO transform depends on or modifies alpha";
            return {};
        }
        const auto prev=result.elements;
        for (unsigned j=0;j<4;++j) {
            for (unsigned i=0;i<3;++i) {
                double v=j==3 ? b[i] : 0.;
                for (unsigned k=0;k<3;++k) { v+=a[i*4+k]*prev[j*4+k]; }
                result.elements[j*4+i]=static_cast<float>(v);
                if (!std::isfinite(result.elements[j*4+i])) {
                    diagnostic="Non-finite OCIO matrix";
                    return {};
                }
            }
        }
    }
    return result;
}
#endif

Mat4f compile_matrix(const Primaries &g) {
    const auto &m=g.matrix;
#ifdef PSYCLES_WITH_OCIO
    const double a[16]{
        m[0],m[1],m[2],0., m[3],m[4],m[5],0.,
        m[6],m[7],m[8],0., 0.,0.,0.,1.};
    auto transform=OCIO::MatrixTransform::Create();
    transform->setMatrix(a);
    // A default ACES view would adapt the illuminant; use a raw config.
    std::string diagnostic;
    auto out=matrix_from_processor(OCIO::Config::CreateRaw()->getProcessor(transform),diagnostic);
    if (!out) { throw std::runtime_error(diagnostic); }
    return *out;
#else
    Mat4f out;
    for (unsigned j=0;j<3;++j) {
        for (unsigned i=0;i<3;++i) { out.elements[4*j+i]=float(m[i*3+j]); }
    }
    return out;
#endif
}
} // namespace

std::optional<Space> linear_light_space(const Chromaticities &xy) noexcept {
    for (const auto &v : lights) {
        if (std::equal(v.xy.begin(),v.xy.end(),xy.begin(),
            [](float a,float b){return std::abs(a-b)<.0001f;})) { return v.space; }
    }
    return {};
}
Vec3f linear_light_luminance(Space space) noexcept {
    for (const auto &v : lights) if (v.space==space) { return v.luma; }
    return lights[3].luma;
}
const Mat4f &linear_light_matrix(Space space) {
    static const Mat4f identity{};
    if (space==Space::rec709) { return identity; }
    static const Mat4f matrices[]{
        compile_matrix(lights[0]), compile_matrix(lights[1]), compile_matrix(lights[2])};
    for (std::size_t i=0;i<std::size(matrices);++i) {
        if (lights[i].space==space) { return matrices[i]; }
    }
    throw std::invalid_argument("Unknown linear light space");
}
Vec3f evaluate_color_matrix(const Mat4f &matrix, Vec3f rgb) noexcept {
    const auto &e=matrix.elements;
    const auto row=[&](int i) { return e[i]*rgb.x+e[i+4]*rgb.y+e[i+8]*rgb.z+e[i+12]; };
    return {row(0),row(1),row(2)};
}
bool linear_light_uses_ocio() noexcept {
#ifdef PSYCLES_WITH_OCIO
    return true;
#else
    return false;
#endif
}

std::optional<Mat4f> ocio_config_matrix(
    const std::string &filename, const std::string &source,
    const std::string &destination, std::string &diagnostic) {
    diagnostic.clear();
#ifdef PSYCLES_WITH_OCIO
    try {
        auto config=OCIO::Config::CreateFromFile(filename.c_str());
        return matrix_from_processor(
            config->getProcessor(source.c_str(),destination.c_str()),diagnostic);
    } catch(const OCIO::Exception &e) {
        diagnostic=e.what();
        return {};
    }
#else
    (void)filename; (void)source; (void)destination;
    diagnostic="Config-based colour transforms require an OpenColorIO build";
    return {};
#endif
}
} // namespace psycles::io
