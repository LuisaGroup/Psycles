#include "../../../world/geometry/indexed_quad_access.h"
#include "triangle_primitive.h"

#include "../../../shaders/context/shader_identity.h"
#include "primitive_material.h"

#include <utility>

namespace psycles::render::detail {
namespace {

class BindlessTrianglePrimitiveComponent final
    : public TrianglePrimitiveComponent {

private:
  std::shared_ptr<const PrimitiveMaterialComponent> _material;

public:
  BindlessTrianglePrimitiveComponent()
      : _material{make_primitive_material_component()} {}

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
      material_slot = _material->triangle_material_slot(scene, geometry, resolved_primitive_id);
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

    auto material = _material->emit(scene, resolved_instance_id, instance,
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
            .material_binding = std::move(material.binding),
            .packed_surface_shader = std::move(material.packed_surface_shader),
            .source_object_index = std::move(material.source_object_index),
            .source_primitive_index = std::move(source_primitive_index),
            .has_volume = std::move(material.has_volume),
            .may_emit = std::move(material.may_emit),
            .has_transparent_shadow =
                std::move(material.has_transparent_shadow),
            .triangle_emission_sampling =
                std::move(material.triangle_emission_sampling)};
  }
};

} // namespace

VolumeStackEntry TrianglePrimitiveContext::volume_stack_entry() const noexcept {
  const auto valid = has_volume & ((material_binding.source_shader_index !=
                                    shaders::identity::invalid_index) |
                                   (material_binding.material_identity !=
                                    shaders::identity::invalid_index));
  return {.object = source_object_index,
          .shader = packed_surface_shader,
          .surface_tag = material_binding.surface_tag,
          .parameter_block = material_binding.parameter_block,
          .instance_id = instance_id,
          .sample_method = material_binding.volume_sampling,
          .valid = valid};
}

std::shared_ptr<const TrianglePrimitiveComponent>
make_triangle_primitive_component() {
  return std::make_shared<BindlessTrianglePrimitiveComponent>();
}

} // namespace psycles::render::detail
