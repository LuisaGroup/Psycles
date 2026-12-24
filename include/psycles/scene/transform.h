#pragma once

#include <psycles/core/math.h>

namespace psycles::contract {

struct MotionTransformKey {
    float time{};
    Mat4f transform;
};
using MotionTransform = MotionTransformKey;

} // namespace psycles::contract
