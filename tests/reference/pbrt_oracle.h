#pragma once

#include <array>
#include <cmath>
#include <optional>

// Keep the official PBRT library and headers in their native C++17 TU.
// Only POD directions and samples cross the test boundary.
namespace pbrt_oracle {

struct V { float x,y,z; };
struct Result { V wi; std::array<float,3> f; float pdf; };
inline V operator+(V a,V b) { return {a.x+b.x,a.y+b.y,a.z+b.z}; }
inline V operator-(V a,V b) { return {a.x-b.x,a.y-b.y,a.z-b.z}; }
inline V operator*(float a,V b) { return {a*b.x,a*b.y,a*b.z}; }
inline float dot(V a,V b) { return a.x*b.x+a.y*b.y+a.z*b.z; }
inline float length(V a) { return std::sqrt(dot(a,a)); }
inline V unit(V a) { return (1.f/length(a))*a; }

float density(float x,float y,float z);
void load(const char *path);
Result evaluate(V wo,V wi);
std::optional<Result> sample(V wo,float x,float y);

} // namespace pbrt_oracle
