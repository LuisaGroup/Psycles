#include "../../../../world/geometry/indexed_quad_access.h"
#include "triangle_primitive.h"


#include <utility>

namespace psycles::render::detail {
namespace {

class BindlessTrianglePrimitiveComponent final
    : public TrianglePrimitiveComponent {

public:
  TrianglePrimitiveContext
  emit(const std::shared_ptr<SceneData> &scene,
       Expr<std::uint32_t> instance_id,
       Expr<std::uint32_t> primitive_id) const noexcept override {
    UInt resolved_instance_id = instance_id;
    UInt resolved_primitive_id = primitive_id;
    Var<InstanceGpu> instance =
        scene->instance_buffer->read(resolved_instance_id);
    Var<GeometryGpu> geometry =
        scene->geometry_buffer->read(instance.geometry_index);
    Var<Triangle> triangle;
    UInt material_slot;
    Bool smooth;
    const auto dense = [&] {
      triangle = scene->heap->buffer<Triangle>(geometry.bindless_base).read(resolved_primitive_id);
      material_slot =
          primitive_material_slot(scene, geometry, resolved_primitive_id);
      smooth = scene->heap->buffer<luisa::uint>(geometry.bindless_base + 8u)
                   .read(resolved_primitive_id) != 0u;
    };
    if (scene->indexed_quads) {
      $if(indexed::is_primitive(*scene, geometry.source_primitive_offset)) {
        const auto ids = indexed::triangle(*scene, geometry.source_primitive_offset + resolved_primitive_id);
        triangle.i0 = ids.x;
        triangle.i1 = ids.y;
        triangle.i2 = ids.z;
        material_slot = 0u;
        smooth = true;
      }
      $else { dense(); };
    } else { dense(); }

    auto material = bind_primitive(scene, resolved_instance_id, instance,
                                   geometry, material_slot, smooth);
    UInt source_primitive_index =
        geometry.source_primitive_offset + resolved_primitive_id;
    return {.instance_id = std::move(resolved_instance_id),
            .primitive_id = std::move(resolved_primitive_id),
            .instance = std::move(instance),
            .geometry = std::move(geometry),
            .triangle = std::move(triangle),
            .material_slot = std::move(material_slot),
            .smooth = std::move(smooth),
            .material = std::move(material),
            .source_primitive_index = std::move(source_primitive_index)};
  }
};

} // namespace

std::shared_ptr<const TrianglePrimitiveComponent>
make_triangle_primitive_component() {
  return std::make_shared<BindlessTrianglePrimitiveComponent>();
}

} // namespace psycles::render::detail
