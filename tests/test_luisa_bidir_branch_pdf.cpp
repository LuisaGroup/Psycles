// SPDX-License-Identifier: Apache-2.0
#include "../src/render/integrators/transport/bidir/connection_surface.h"
#include "../src/render/integrators/transport/bidir/mis.h"
#include "../src/render/integrators/transport/bidir/subsurface.h"
#include "../src/render/integrators/transport/bidir/surface.h"
#include "../src/render/shaders/context/kernel_globals.h"
#include "../src/render/shaders/context/shadow.h"
#include "../src/render/world/compiled_scene.h"
#include "../src/render/world/scene_data.h"

#include <psycles/compiler/graph/core_nodes.h>
#include <psycles/core/device/pack.h>
#include <psycles/core/device/transform.h>
#include <psycles/platform/device_execution.h>
#include <psycles/render/schedule/renderer.h>
#include <psycles/render/sensors/projection.h>
#include <psycles/scene/render.h>
#include <psycles/scene/scene.h>

#include <luisa/luisa-compute.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>

namespace {

namespace b = psycles::render;
namespace bd = psycles::render::detail;
namespace bdb = psycles::render::detail::bidir;
namespace c = psycles::scene;
namespace nc = psycles::compiler::node_type;
namespace shaders = psycles::render::shaders;

using luisa::compute::BufferFloat;
using luisa::compute::Context;
using luisa::compute::Device;
using luisa::compute::Kernel1D;
using luisa::compute::Stream;
using luisa::compute::Var;
using luisa::compute::make_float2;
using luisa::compute::make_float3;
using luisa::compute::make_ray;
using luisa::compute::synchronize;

void require(bool condition, const std::string &message) {
  if (!condition) {
    throw std::runtime_error(message);
  }
}

[[nodiscard]] c::ShaderGraph make_solid_background_shader(
    psycles::Vec3f color, float strength) {
  c::ShaderGraph g;
  const auto bg = g.add_node(nc::background, "Bg");
  require(g.set_input(bg, "Color", c::SocketValue::color(color)) &&
              g.set_input(bg, "Strength", c::SocketValue::floating(strength)),
          "failed to configure background shader");
  g.set_root(c::ShaderDomain::surface, c::OutputRef{bg, "Closure"});
  return g;
}

[[nodiscard]] c::ShaderGraph make_solid_diffuse_shader(psycles::Vec3f color) {
  c::ShaderGraph g;
  const auto diff = g.add_node(nc::diffuse_bsdf, "Diff");
  require(g.set_input(diff, "Color", c::SocketValue::color(color)) &&
              g.set_input(diff, "Roughness", c::SocketValue::floating(0.0f)),
          "failed to configure diffuse shader");
  g.set_root(c::ShaderDomain::surface, c::OutputRef{diff, "Closure"});
  return g;
}

[[nodiscard]] psycles::Mat4f make_frame(
    psycles::Vec3f ax, psycles::Vec3f ay, psycles::Vec3f az, psycles::Vec3f pos) {
  psycles::Mat4f m{};
  m.elements = {
      ax.x, ax.y, ax.z, 0.0f,
      ay.x, ay.y, ay.z, 0.0f,
      az.x, az.y, az.z, 0.0f,
      pos.x, pos.y, pos.z, 1.0f};
  return m;
}

[[nodiscard]] c::TriangleMeshDesc make_uv_quad(
    psycles::Vec3f p0, psycles::Vec3f p1, psycles::Vec3f p2, psycles::Vec3f p3,
    psycles::Vec3f normal, float u_rep, float v_rep, c::MaterialId mat_id) {
  c::TriangleMeshDesc mesh;
  mesh.positions = {p0, p1, p2, p3};
  mesh.normals = {c::MeshAttributeDomain::point, {normal, normal, normal, normal}};
  mesh.uv = {c::MeshAttributeDomain::corner,
             {{0.0f, 0.0f},
              {u_rep, 0.0f},
              {u_rep, v_rep},
              {0.0f, 0.0f},
              {u_rep, v_rep},
              {0.0f, v_rep}}};
  mesh.triangles = {{0u, 1u, 2u}, {0u, 2u, 3u}};
  mesh.material_slots = {mat_id};
  mesh.triangle_material_slots = {0u, 0u};
  return mesh;
}

[[nodiscard]] c::CameraDesc make_test_camera(float aperture_radius = 0.0f) {
  return c::CameraDesc{
      .projection = c::CameraProjection::perspective,
      .transform = make_frame(
          {1.0f, 0.0f, 0.0f}, {0.0f, 1.0f, 0.0f}, {0.0f, 0.0f, 1.0f},
          {0.0f, 0.0f, 4.0f}),
      .field_of_view = 1.0f,
      .horizontal_field_of_view = 1.0f,
      .sensor_fit = c::CameraSensorFit::vertical,
      .aperture_radius = aperture_radius,
      .focal_distance = 4.0f};
}

[[nodiscard]] c::ShaderGraph make_mixed_principled_bssrdf_shader() {
  c::ShaderGraph g;
  const auto p = g.add_node(nc::principled_bsdf, "mixed_coat_sss");
  require(g.set_property(p, "SubsurfaceMethod", c::SocketValue::string("RANDOM_WALK")) &&
              g.set_input(p, "BaseColor", c::SocketValue::color({0.85f, 0.45f, 0.30f})) &&
              g.set_input(p, "SubsurfaceWeight", c::SocketValue::floating(0.65f)) &&
              g.set_input(p, "SubsurfaceRadius", c::SocketValue::vector({1.0f, 0.40f, 0.18f})) &&
              g.set_input(p, "SubsurfaceScale", c::SocketValue::floating(0.08f)) &&
              g.set_input(p, "SubsurfaceIOR", c::SocketValue::floating(1.45f)) &&
              g.set_input(p, "Roughness", c::SocketValue::floating(0.22f)) &&
              g.set_input(p, "IOR", c::SocketValue::floating(1.45f)) &&
              g.set_input(p, "SpecularIORLevel", c::SocketValue::floating(0.5f)),
          "failed to configure mixed Principled BSDF+BSSRDF shader");
  g.set_root(c::ShaderDomain::surface, c::OutputRef{p, "Closure"});
  return g;
}

void run_order_and_mis_check(Device &device, Stream &stream, bool mixed) {
  c::SceneSnapshot snap;
  snap.materials.emplace(
      c::MaterialId{100u},
      c::MaterialDesc{.name = "World",
                      .shader = make_solid_background_shader({0.1f, 0.1f, 0.1f}, 0.5f),
                      .source_metadata = c::MaterialSourceMetadata{.shader_index = 0u}});
  snap.world_shader = c::MaterialId{100u};
  snap.materials.emplace(
      c::MaterialId{1u},
      c::MaterialDesc{
          .name = "Surf",
          .shader = mixed ? make_mixed_principled_bssrdf_shader()
                          : make_solid_diffuse_shader({0.7f, 0.7f, 0.7f}),
          .source_metadata = c::MaterialSourceMetadata{.shader_index = 1u}});
  snap.geometries.emplace(
      c::GeometryId{1u},
      make_uv_quad({-1.0f, -1.0f, 0.0f}, {1.0f, -1.0f, 0.0f},
                   {1.0f, 1.0f, 0.0f}, {-1.0f, 1.0f, 0.0f},
                   {0.0f, 0.0f, 1.0f}, 1.0f, 1.0f, c::MaterialId{1u}));
  snap.instances.emplace(
      c::InstanceId{1u},
      c::InstanceDesc{.geometry = c::GeometryId{1u},
                      .source_metadata = c::InstanceSourceMetadata{.object_index = 0u}});
  const auto cam = make_test_camera(0.0f);
  snap.cameras.emplace(c::CameraId{1u}, cam);
  snap.active_camera = c::CameraId{1u};

  b::Engine engine{Device{device.impl_shared()}, b::EngineConfig{}};
  const auto comp = engine.compile_scene(snap);
  require(comp.ok() && comp.scene != nullptr, "mixed surface fixture compile failed");
  const auto *ds = dynamic_cast<const bd::DeviceScene *>(comp.scene.get());
  require(ds != nullptr && ds->data() != nullptr, "missing DeviceScene");
  const auto scene_data = ds->data();

  const auto proj = b::sensors::make_projection(cam, 16u, 16u);
  bd::RenderKernelParameters params{};
  params.window_width = 16u;
  params.full_width = 16u;
  params.full_height = 16u;
  params.camera_near = cam.near_clip;
  params.camera_far = cam.far_clip;
  params.camera_aperture_ratio = cam.aperture_ratio;
  params.camera_inv_aperture_ratio = 1.0f / cam.aperture_ratio;
  params.camera_horizontal_tangent = proj.horizontal_tangent;
  params.camera_vertical_tangent = proj.vertical_tangent;
  params.camera_transform = psycles::core::device::pack(cam.transform);
  params.camera_inverse_transform = luisa::inverse(params.camera_transform);
  params.camera_raster_to_camera = psycles::core::device::pack(proj.raster_to_camera);
  params.camera_dx = psycles::core::device::pack(proj.dx);
  params.camera_dy = psycles::core::device::pack(proj.dy);
  params.max_bounces = 8u;

  const bool has_sss = bdb::bidir_scene_has_subsurface(*scene_data);
  require(has_sss == mixed, "unexpected scene SSS support");

  Kernel1D k = [scene_data](Var<bd::RenderKernelParameters> rp, BufferFloat out) noexcept {
    const auto wi = make_float3(0.0f, 0.0f, 1.0f);
    const auto history = bdb::SurfaceHistory::camera();
    Var<bdb::BidirVertexGpu> v{};
    v.p = make_float3(0.0f, -0.5f, 0.0f);
    v.ng = wi;
    v.ns = wi;
    v.wo = wi;
    v.beta = make_float3(1.0f);
    v.bary = make_float2(0.25f, 0.25f);
    v.inst_id = 0u;
    v.prim_id = 0u;
    v.packed_type_flags = bdb::pack_type_flags(bdb::kVertSurface, 0u);
    v.incident_history = history.bits;
    v.incident_distance = 4.0f;
    v.sss_weight = make_float3(1.0f);
    v.min_bsdf_pdf = 1.0e20f;
    Var<bdb::BidirVertexGpu> prev{};
    prev.p = v.p + wi * 4.0f;
    prev.ng = -wi;
    prev.packed_type_flags = bdb::pack_type_flags(bdb::kVertSurface, 0u);
    prev.sss_weight = make_float3(1.0f);
    {
      bdb::BidirSurfaceContext ctx{scene_data, rp, c::CameraProjection::perspective};
      const auto ray = make_ray(v.p + wi * 4.0f, -wi, 0.0f, 1.0e30f);
      bdb::visit_surface_hit(
          scene_data, ctx, rp, ray, v.inst_id, v.prim_id, v.bary, 4.0f, history,
          [&](shaders::ShaderData &sd, const shaders::ClosurePool &pool,
              const shaders::TransformState &, const shaders::TriangleVertices &,
              const shaders::TriangleNormals &, luisa::compute::Bool) noexcept {
            out.write(0u, bdb::bidir_pool_bsdf_selection_prob(*scene_data, sd, pool));
            const auto eval = bdb::bidir_bsdf_eval(ctx, sd, pool, wi, b::physical_radiance);
            out.write(1u, eval.pdf_w);
          });
    }
    // Both recorders evaluate the exact same vertex, normal, closure mixture,
    // and directions; only the host order of forward vs reverse queries differs.
    auto record = [&](bool reverse_first, unsigned base) noexcept {
      bdb::BidirSurfaceContext ctx{scene_data, rp, c::CameraProjection::perspective};
      const bdb::ConnectionSurface surface{scene_data, ctx, rp, true};
      auto reverse = [&]() noexcept {
        const auto rev = surface.evaluate_reverse(
            b::adjoint_importance, v, prev, wi, wi, 4.0f);
        out.write(base, rev.camera_branch_prob);
        out.write(base + 1u, rev.cam_pdf_w);
        out.write(base + 2u, rev.previous_pdf);
        // Synthetic 3-light-vertex + 2-camera-vertex path with unit ratios
        // everywhere else to isolate the camera-branch MIS contribution.
        bdb::LocalVertices light;
        bdb::LocalVertices camera;
        Var<bdb::BidirVertexGpu> l{};
        l.pdf_fwd = 1.0f;
        l.pdf_rev = 1.0f;
        l.packed_type_flags = bdb::pack_type_flags(bdb::kVertLight, 0u);
        light.write(0u, l);
        l.packed_type_flags = bdb::pack_type_flags(bdb::kVertSurface, 0u);
        light.write(1u, l);
        light.write(2u, l);
        camera.write(1u, l);
        l.packed_type_flags = bdb::pack_type_flags(bdb::kVertCamera, 0u);
        camera.write(0u, l);
        const auto weight = bdb::connection_weight(
            bdb::BidirLightMeta{}, light, camera, l, 3u, 2u,
            1.0f, 1.0f, rev.camera_branch_prob, rev.previous_pdf, false, false);
        out.write(base == 2u ? 10u : 11u, weight);
      };
      if (reverse_first) {
        reverse();
      }
      const auto fwd = surface.evaluate_forward(b::physical_radiance, v, prev, wi);
      out.write(base + 3u, fwd.fwd_pdf_w);
      if (!reverse_first) {
        reverse();
      }
    };
    record(false, 2u);
    record(true, 6u);
  };

  auto shader = device.compile(k);
  auto dev_out = device.create_buffer<float>(12u);
  std::array<float, 12u> o{};
  stream << shader(params, dev_out).dispatch(1u) << dev_out.copy_to(o.data()) << synchronize();

  std::cout << std::setprecision(9) << "branch mixed=" << mixed
            << " pool=" << o[0] << " eval_pdf=" << o[1] << "\n";
  require(o[0] > 0.0f && (mixed ? o[0] < 1.0f : o[0] == 1.0f) &&
              o[1] > 0.0f && std::isfinite(o[1]),
          "invalid material control");

  const auto match = [](float a, float b_val) noexcept {
    return std::isfinite(a) &&
           std::abs(a - b_val) <= 1.0e-6f * std::max(1.0f, std::abs(b_val));
  };
  bool good = true;
  for (unsigned i : {2u, 6u}) {
    std::cout << (i == 2u ? "forward_first " : "reverse_first ") << "p=" << o[i]
              << " pdf_w=" << o[i + 1u] << " pdf_a=" << o[i + 2u]
              << " forward=" << o[i + 3u] << "\n";
    good &= match(o[i], o[0]) && match(o[i + 1u], o[1] / o[0]) &&
            match(o[i + 2u], o[1] / o[0] / 16.0f) && match(o[i + 3u], o[1]);
  }
  // Balance-heuristic sum starts at 1, camera contributes 1, light contributes
  // p_B, p_B*pdf_area, and p_B*pdf_area where pdf_area = eval_pdf / (16 * p_B).
  const float expected = 1.0f / (2.0f + o[0] + 2.0f * o[1] / 16.0f);
  std::cout << "MIS expected=" << expected << " forward_first=" << o[10]
            << " reverse_first=" << o[11] << "\n";
  good &= match(o[10], expected) && match(o[11], expected);
  require(good, "Calling order or missing camera-side branch prob corrupted reverse PDF / MIS");
}

} // namespace

int main(int argc, char **argv) try {
  std::cout << std::unitbuf;
  const std::string backend = (argc > 1 && argv[1][0] != '\0') ? argv[1] : "fallback";
  Context context{argv[0]};
  auto device = context.create_device(backend);
  auto stream = device.create_stream();
  run_order_and_mis_check(device, stream, false);
  run_order_and_mis_check(device, stream, true);
  std::cout << "luisa_bidir_branch_pdf PASS (" << backend << ")\n";
  return 0;
} catch (const std::exception &ex) {
  std::cerr << "FAILED: " << ex.what() << "\n";
  return 1;
}
