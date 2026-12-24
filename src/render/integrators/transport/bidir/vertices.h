#pragma once

#include "common.h"

namespace psycles::luisa_backend::detail::bidir {

// The scalar reference retains stack-local arrays. A suspendable walk
// keeps its vertices in the scratch space reused for subsequent mutations.
struct LocalVertices {
  ArrayVar<BidirVertexGpu, kMaxSubpathVerts> values;

  [[nodiscard]] Var<BidirVertexGpu> operator[](UInt i) const noexcept { return values[i]; }
  void write(UInt i, const Var<BidirVertexGpu> &v) noexcept { values[i] = v; }
};

struct BufferedVertices {
  const BufferVar<BidirVertexGpu> &values;
  UInt base;

  [[nodiscard]] Var<BidirVertexGpu> operator[](UInt i) const noexcept { return values.read(base + i); }
  void write(UInt i, const Var<BidirVertexGpu> &v) noexcept { values.write(base + i, v); }
};

// Transposed wavefront storage is indexed by depth, then by lane.
// All three views select their address calculation while recording the AST.
struct StridedVertices {
  const BufferVar<BidirVertexGpu> &values;
  const UInt &base;
  const UInt &stride;

  [[nodiscard]] Var<BidirVertexGpu> operator[](UInt i) const noexcept {
    return values.read(base + i * stride);
  }
  void write(UInt i, const Var<BidirVertexGpu> &v) const noexcept {
    values.write(base + i * stride, v);
  }
};

} // namespace psycles::luisa_backend::detail::bidir
