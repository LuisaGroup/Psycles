#pragma once

#include <string>
#include <vector>

namespace psycles::contract {
struct TriangleMeshDesc;
}

namespace psycles::luisa_backend::detail {

struct GeometryUpload;
struct GeometryAttributeResidency;

// A named MikkTSpace frame is derived from the UV layer selected by
// the shader. A frontend need not serialize placeholder tangents.
void append_cycles_named_uv_layers(
    GeometryUpload &upload,
    const contract::TriangleMeshDesc &geometry,
    const GeometryAttributeResidency &residency,
    std::vector<std::string> &diagnostics);

// Rebuild the current corner tangent attributes from the current positions,
// normals, topology, and raw UV layers. The implementation is the same
// MikkTSpace revision used by the aligned Cycles checkout.
// Named UV requests still rebuild when the default frame has no consumer.
void recompute_cycles_tangent_space(
    GeometryUpload &upload, bool default_tangents_needed = true);

// Named ORIGINAL-base attributes are separate immutable bindings. Call this
// once after constructing the initial MikkTSpace frames and before any true
// displacement modifies the current attributes.
void initialize_cycles_undisplaced_tangent_space(GeometryUpload &upload);

}// namespace psycles::luisa_backend::detail
