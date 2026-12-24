#include "shader_data.h"
#include <psycles/platform/vector_math.h>

#include "evaluation.h"
#include "transform.h"
#include "../../schedule/memory/ooc/instance_partition_cache.h"
#include "../../world/scene_data.h"

#include <psycles/platform/transform.h>

namespace psycles::render::detail {
using namespace luisa::compute;
namespace abi = compiler::svm;

shaders::TransformState ray_transforms(
    const std::shared_ptr<SceneData> &scene, const UInt &object_index,
    const Var<RenderKernelParameters> &parameters,
    const PartitionHitPayload *partition_hit) noexcept {
  const auto object_to_world = [scene, object_index]() noexcept {
    return shaders::detail::unpack_transform(
        scene->shader_runtime->objects->read_object(object_index).tfm);
  };
  const auto world_to_object = [scene, object_index]() noexcept {
    return shaders::detail::unpack_transform(
        scene->shader_runtime->objects->read_object(object_index).itfm);
  };
  if (partition_hit == nullptr) {
    return {parameters.camera_transform, parameters.camera_inverse_transform,
            object_to_world, world_to_object};
  }
  const Bool is_part = partition_hit->is_partitioned();
  const auto part_o2w = partition_o2w_from_rows(
      partition_hit->o2w_r0, partition_hit->o2w_r1, partition_hit->o2w_r2);
  const auto part_inv = partition_w2o_and_neg_scale(
      partition_hit->o2w_r0, partition_hit->o2w_r1, partition_hit->o2w_r2);
  return {parameters.camera_transform, parameters.camera_inverse_transform,
          [object_to_world, is_part, part_o2w]() noexcept {
            return partition_select_float4x4(object_to_world(), part_o2w, is_part);
          },
          [world_to_object, is_part, part_w2o = part_inv.w2o]() noexcept {
            return partition_select_float4x4(world_to_object(), part_w2o, is_part);
          }};
}

void set_shader_backfacing(shaders::ShaderData &sd) noexcept {
  $if(dot(sd.Ng, sd.wi) < 0.0f) {
    sd.flag |= static_cast<unsigned>(abi::SD_BACKFACING);
    sd.N = -sd.N;
    sd.Ng = -sd.Ng;
    sd.dPdu = -sd.dPdu;
    sd.dPdv = -sd.dPdv;
  };
}

// Cycles differential_dudv_compact, including its stable-axis selection and
// exact zero-determinant branch. There is no application epsilon clamp.
void set_shader_uv_differentials(shaders::ShaderData &sd) noexcept {
  auto dP = shaders::detail::differential_from_compact(sd.Ng, sd.dP);
  auto dPdu = def(sd.dPdu);
  auto dPdv = def(sd.dPdv);
  const auto n = abs(sd.Ng);
  $if((n.z < n.x) | (n.z < n.y)) {
    $if((n.y < n.x) | (n.y < n.z)) {
      dPdu.x = dPdu.y;
      dPdv.x = dPdv.y;
      dP.dx.x = dP.dx.y;
      dP.dy.x = dP.dy.y;
    };
    dPdu.y = dPdu.z;
    dPdv.y = dPdv.z;
    dP.dx.y = dP.dx.z;
    dP.dy.y = dP.dy.z;
  };
  Float determinant = dPdu.x * dPdv.y - dPdv.x * dPdu.y;
  $if(determinant != 0.0f) { determinant = 1.0f / determinant; };
  sd.du.dx = (dP.dx.x * dPdv.y - dP.dx.y * dPdv.x) * determinant;
  sd.dv.dx = (dP.dx.y * dPdu.x - dP.dx.x * dPdu.y) * determinant;
  sd.du.dy = (dP.dy.x * dPdv.y - dP.dy.y * dPdv.x) * determinant;
  sd.dv.dy = (dP.dy.y * dPdu.x - dP.dy.x * dPdu.y) * determinant;
}

void setup_triangle_shader_data(const shaders::KernelGlobals &kg,
                                      const shaders::TransformState &transforms,
                                      const shaders::TriangleVertices &vertices,
                                      shaders::ShaderData &sd,
                                      shaders::TriangleNormals *out_normals) noexcept {
  const auto transform_applied =
      (sd.object_flag & shaders::shader_data_object_transform_applied) != 0u;
  sd.dPdu = vertices.v1 - vertices.v0;
  sd.dPdv = vertices.v2 - vertices.v0;
  sd.P = vertices.v0 + sd.u * sd.dPdu + sd.v * sd.dPdv;
  $if(!transform_applied) {
    sd.P = platform::transform::point(transforms.fetch_object_to_world(), sd.P);
  };
  const auto negative_scale_applied =
      transform_applied &
      ((sd.object_flag &
        static_cast<unsigned>(abi::SD_OBJECT_NEGATIVE_SCALE)) != 0u);
  sd.Ng = platform::vector_math::normalize_unchecked(select(cross(sd.dPdu, sd.dPdv),
                                             cross(sd.dPdv, sd.dPdu),
                                             negative_scale_applied));
  sd.N = sd.Ng;
  $if((sd.shader & shaders::shader_smooth_normal) != 0u) {
    const auto normals = shaders::detail::triangle_normals(kg, sd);
    if (out_normals != nullptr) {
      *out_normals = normals;
    }
    const auto smooth =
        platform::vector_math::normalize_with_length_floor((1.0f - sd.u - sd.v) * normals.n0 +
                                         sd.u * normals.n1 + sd.v * normals.n2);
    sd.N = select(smooth, sd.Ng, all(smooth == 0.0f));
  };
  $if(!transform_applied) {
    shaders::detail::object_normal_transform(sd.N, transforms, sd, false);
    shaders::detail::object_normal_transform(sd.Ng, transforms, sd, false);
    shaders::detail::object_dir_transform(sd.dPdu, transforms, sd, false);
    shaders::detail::object_dir_transform(sd.dPdv, transforms, sd, false);
  };
  // A centroid decision alone is insufficient for varying normals and
  // nonuniform scales. Test the interpolated shading normal in world space
  // before the common incoming-ray backface adjustment.
  if (const auto code = kg.normal_vector_code(sd.object)) {
    sd.Ng = select(sd.Ng, -sd.Ng, (*code != 0u) & (dot(sd.Ng,sd.N) < 0.f));
  }
}

} // namespace psycles::render::detail
