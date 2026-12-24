#pragma once

#include <psycles/render/math/native_vector_math.h>

namespace psycles::luisa_backend::cycles_sample_mapping {

struct OrthonormalBasis {
    luisa::compute::Float3 tangent;
    luisa::compute::Float3 bitangent;
};

// Cycles fixes the otherwise free rotation around a normal with this
// algebraic basis. Keeping that convention is required for
// bitwise-correlated sample dimensions: an arbitrary valid basis
// preserves the PDF but sends the same RNG pair to a different
// world-space direction.
[[nodiscard]] inline OrthonormalBasis make_orthonormals(
    luisa::compute::Float3 normal) noexcept {
    using namespace luisa::compute;
    const auto general = make_float3(
        normal.z - normal.y, normal.x - normal.z, normal.y - normal.x);
    const auto equal_components = make_float3(
        normal.z - normal.y, normal.x + normal.z, -normal.y - normal.x);
    const auto use_general =
        (normal.x != normal.y) | (normal.x != normal.z);
    const auto tangent =
        normalize(select(equal_components, general, use_general));
    return {.tangent = tangent, .bitangent = cross(normal, tangent)};
}

// Cycles' Sheen LTC fixes its azimuthal frame with the incoming direction
// when that tangent is usable, and falls back to make_orthonormals otherwise.
// safe_normalize here has the exact zero-only contract from Cycles; its
// accepted-domain arithmetic remains backend-native.
[[nodiscard]] inline OrthonormalBasis make_orthonormals_safe_tangent(
    luisa::compute::Float3 normal,
    luisa::compute::Float3 candidate_tangent) noexcept {
    using namespace luisa::compute;
    const auto unnormalized_bitangent =
        cross(normal, candidate_tangent);
    const auto bitangent =
        native_vector_math::safe_normalize_nonzero(
            unnormalized_bitangent);
    const auto candidate = OrthonormalBasis{
        .tangent = cross(bitangent, normal),
        .bitangent = bitangent};
    const auto fallback = make_orthonormals(normal);
    const auto valid = dot(bitangent, bitangent) >= 0.99f;
    return {
        .tangent = select(fallback.tangent, candidate.tangent, valid),
        .bitangent = select(
            fallback.bitangent, candidate.bitangent, valid)};
}

// Cycles' anisotropic microfacet path deliberately uses the unsafe tangent
// basis: a linked degenerate tangent is material data, not an instruction to
// substitute an unrelated azimuth. Setup makes this basis observable only
// when alpha_x != alpha_y.
[[nodiscard]] inline OrthonormalBasis make_orthonormals_tangent(
    luisa::compute::Float3 normal,
    luisa::compute::Float3 tangent) noexcept {
    using namespace luisa::compute;
    const auto bitangent = native_vector_math::normalize_unchecked(
        cross(normal, tangent));
    return {
        .tangent = cross(bitangent, normal),
        .bitangent = bitangent};
}

} // namespace psycles::luisa_backend::cycles_sample_mapping
