#include "../src/render/shaders/context/shader_identity.h"
#include "../src/render/world/geometry/indexed_quad_traversal.h"
#include "../src/render/schedule/memory/geometry_residency_plan.h"
#include "../src/render/world/shaders/scene.h"
#include "../src/render/world/geometry.h"

#include <psycles/compiler/graph/core_nodes.h>
#include <psycles/render/shaders/context/shader.h>

#include <array>
#include <bit>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <map>
#include <string>
#include <string_view>
#include <vector>

#include <luisa/luisa-compute.h>

namespace {

using namespace psycles;
using namespace psycles::compiler;
using namespace psycles::compiler::svm;
using namespace psycles::scene;
using namespace psycles::render::detail;
using namespace luisa::compute;

void require(bool condition, std::string_view message) {
  if (!condition) {
    std::cerr << message << '\n';
    std::exit(EXIT_FAILURE);
  }
}

// Exercise the production DSL fetchers with both kinds of index and shader
// block, odd sizes, nonzero bases, and deltas at the 16-bit boundary. Mix
// block types within a single dispatch group to catch lane-dependent errors.
void test_packed_shader_indices(Device &device) {
  namespace tp = psycles::render::detail::triangle_packing;
  constexpr auto count = 131087u;
  std::vector<tp::Triple> indices(count);
  std::vector<std::uint32_t> materials(count);
  for (auto i = 0u; i < count; ++i) {
    const auto block = i >> tp::block_bits;
    const auto base = 113u * block + 37u;
    indices[i] = {base + (i & 63u), base + 65535u,
                  block % 3u ? base : (0xf0030000u ^ (i * 27077u))};
    materials[i] = block % 5u ? tp::inline_shader | block : i;
  }
  auto packed = indices;
  auto directory = materials;
  tp::Stats stats;
  require(tp::encode(packed, directory, stats) && stats.extended_blocks &&
              stats.relative_blocks && stats.mixed_shaders,
          "packed triangle test did not exercise all layouts");
  auto pairs = device.create_buffer<tp::Triple>(packed.size());
  auto headers = device.create_buffer<std::uint32_t>(directory.size());
  auto output = device.create_buffer<luisa::uint4>(count);
  Kernel1D kernel = [&](BufferUInt4 out) noexcept {
    // 257 is coprime to count. Adjacent lanes touch different blocks.
    const UInt i = (dispatch_x() * 257u) % count;
    const auto v = packed_geometry::triangle(pairs, headers, i);
    const auto m = packed_geometry::shader(headers, i);
    out.write(i, make_uint4(v.x, v.y, v.z, m));
  };
  auto stream = device.create_stream();
  auto shader = device.compile(kernel);
  std::vector<luisa::uint4> result(count);
  stream << pairs.copy_from(packed.data()) << headers.copy_from(directory.data())
         << shader(output).dispatch(count) << output.copy_to(result.data()) << synchronize();
  for (auto i = 0u; i < count; ++i) {
    const auto &v = result[i];
    require(v.x == indices[i].x && v.y == indices[i].y && v.z == indices[i].z &&
                v.w == materials[i],
            "packed triangle or shader index differs from original 32-bit value");
  }
}

// Check the same bindless readers as procedural intersection and shading.
// Start at a nonzero page boundary and exercise both escape and compact
// records within a warp. Compare integers so no floating-point tolerance
// can hide a flipped bit or a wrong normal/UV address.
void test_packed_vertices(Device &device, bool split) {
  namespace vp = psycles::render::detail::vertex_packing;
  constexpr auto count = 65573u;
  constexpr auto page = 2u * IndexedQuads::page_size;
  std::vector<vp::Word> positions(count), tangents(count), texcoords((count + 1u) / 2u);
  for (auto i = 0u; i < count; ++i) {
    const auto group = i >> vp::group_bits;
    const auto flip = unsigned((group % 3u) == 0u && (i & 1u)) << 31u;
    positions[i] = {(0x3f801234u + i * 117u) ^ flip, 0x40001234u + i * 201u,
                    0x3e880001u + i * 137u, i * 0xabcf9137u};
    auto &st = texcoords[i / 2u];
    st[(i & 1u) * 2u] = (0x3f900000u - i * 7u) ^ flip;
    st[(i & 1u) * 2u + 1u] = (0x3ee11334u + i * 37u) ^ (group % 5u == 0u ? flip : 0u);
    auto &t = tangents[i];
    t = positions[i];
    t[3] = group ^ 0xdead0000u;
    const auto sign = (i & 1u) << 31u;
    // Include zero shifts, the uppermost high bit, a partial group,
    // negative zero and full words across the 64/80-bit boundary.
    switch (group % 5u) {
      case 0u: t[0] = sign; t[2] ^= sign; break;
      case 1u: t[0] = t[1] = t[2] = sign; break;
      case 2u: t[0] = t[2] = sign; t[1] = (i & 1u) * 65535u; break;
      case 3u: t[0] = t[2] = sign; t[1] = (i & 1u) * 65536u; break;
    }
  }
  vp::Stats pos_stats, uv_stats, frame_stats;
  const auto xyz = vp::encode<false, vp::Word>(positions, pos_stats);
  const auto uv = vp::encode<true, vp::Word>(texcoords, uv_stats, split);
  const auto frames = vp::encode_field<vp::Field::tangent, vp::Word>(tangents, frame_stats, true);
  require(uv_stats.spills > uv_stats.short_spills && (uv_stats.short_spills > 0u) == split,
          "UV tail modes missing");
  require(frame_stats.short_spills && frame_stats.short_spills < frame_stats.spills &&
              frame_stats.spills < frame_stats.blocks, "tangent tail modes missing");
  bool rejected = false;
  auto invalid = std::array<vp::Word, 2>{tangents[0], tangents[vp::group_size]};
  try {
    vp::Stats ignored;
    (void)vp::encode_field<vp::Field::tangent, vp::Word>(invalid, ignored, true);
  } catch (const std::logic_error &) { rejected = true; }
  require(rejected, "frame packing accepted a group with multiple owners");
  require(pos_stats.spills && pos_stats.spills < pos_stats.blocks &&
              uv_stats.spills && uv_stats.spills < uv_stats.blocks,
          "vertex test did not exercise both block formats");
  auto scene = std::make_shared<SceneData>();
  scene->device = Device{device.impl_shared()};
  scene->indexed_quads = std::make_shared<IndexedQuads>();
  auto &layout = *scene->indexed_quads;
  layout.first_slot = 1u;
  layout.packed_positions = true;
  layout.packed_uv = true;
  layout.split_uv = split;
  layout.packed_frames = layout.split_frames = true;
  scene->heap = device.create_bindless_array(IndexedQuads::heap_slots + 1u);
  auto pos = device.create_buffer<luisa::uint4>(xyz.size());
  auto st = device.create_buffer<luisa::uint4>(uv.size());
  scene->heap.emplace_on_update(layout.slot(IndexedQuads::position_normal) + 2u, pos);
  scene->heap.emplace_on_update(layout.slot(IndexedQuads::uv) + 1u, st);
  auto frame_data = device.create_buffer<luisa::uint4>(frames.size());
  scene->heap.emplace_on_update(layout.slot(IndexedQuads::tangent) + 2u, frame_data);
  // Force a fully wide page, with an odd owner count and a partial
  // final uint4. Bind it at the last addressable vertex page.
  constexpr auto last = IndexedQuads::page_count - 1u;
  constexpr auto padded = (count + vp::group_size - 1u) & ~(vp::group_size - 1u);
  std::vector<vp::Word> alternate(padded);
  for (auto i = 0u; i < padded; ++i) {
    const auto sign = (i & 1u) << 31u;
    alternate[i] = {sign, sign ^ 0x3f800000u, sign ^ 0x40000000u, i / vp::group_size + 177u};
  }
  vp::Stats overflow;
  auto tight = vp::encode_field<vp::Field::tangent, vp::Word>(alternate, overflow, true);
  require(vp::replace_with_xyz_if_smaller_or_equal<vp::Word, vp::Field::tangent>(alternate, tight),
          "wide frame page should keep XYZ");
  require(tight.size() == ((padded + padded / vp::group_size) * 3u + 3u) / 4u,
          "XYZ frame length with a partial final word");
  auto tight_data = device.create_buffer<luisa::uint4>(tight.size());
  scene->heap.emplace_on_update(layout.slot(IndexedQuads::tangent) + last, tight_data);
  if (split) { layout.xyz_frame_pages[last / 32u] = 1u << (last & 31u); }
  Kernel1D kernel = [&](BufferUInt4 out, BufferUInt2 coordinates, BufferUInt4 frame_out) noexcept {
    const UInt i = (dispatch_x() * 257u) % count;
    const UInt id = i + page;
    const auto p = indexed::vertex_position(*scene, id);
    const auto n = indexed::vertex_normal(*scene, id);
    const auto v = indexed::vertex_uv(*scene, id);
    UInt frame_id = id;
    if (split) { frame_id = select(id, last * IndexedQuads::page_size + i, (i & 1u) != 0u); }
    const auto owner_first = (i & 2u) != 0u;
    const auto t = indexed::packed_frame(*scene, frame_id, owner_first);
    const auto u = indexed::packed_frame(*scene, frame_id, !owner_first);
    const auto value = select(t, u, owner_first);
    frame_out.write(i, make_uint4(value.x, value.y, value.z, select(u.w, t.w, owner_first)));
    out.write(i, make_uint4(p.x.as<luisa::uint>(), p.y.as<luisa::uint>(), p.z.as<luisa::uint>(), n));
    coordinates.write(i, make_uint2(v.x.as<luisa::uint>(), v.y.as<luisa::uint>()));
  };
  auto shader = device.compile(kernel);
  auto stream = device.create_stream();
  auto output = device.create_buffer<luisa::uint4>(count);
  auto st_output = device.create_buffer<luisa::uint2>(count);
  std::vector<vp::Word> result(count);
  std::vector<luisa::uint2> st_result(count);
  auto frame_output = device.create_buffer<luisa::uint4>(count);
  std::vector<vp::Word> decoded(count);
  stream << pos.copy_from(xyz.data()) << st.copy_from(uv.data())
         << frame_data.copy_from(frames.data()) << tight_data.copy_from(tight.data()) << scene->heap.update()
         << shader(output, st_output, frame_output).dispatch(count) << frame_output.copy_to(decoded.data())
         << output.copy_to(result.data()) << st_output.copy_to(st_result.data()) << synchronize();
  for (auto i = 0u; i < count; ++i) {
    require(decoded[i] == (split && (i & 1u) ? alternate[i] : tangents[i]),
            "indexed tangent or generated coordinate owner changed");
  }
  require(result == positions, "indexed position or packed normal changed");
  for (auto i = 0u; i < count; ++i) {
    const auto &v = texcoords[i / 2u];
    require(st_result[i].x == v[(i & 1u) * 2u] && st_result[i].y == v[(i & 1u) * 2u + 1u],
            "indexed UV changed");
  }
}

// Two leaves occupy exactly three words. Begin at the last word of
// a page so the first box straddles two different bindless buffers.
void test_packed_leaf_bounds(Device &device, IndexedQuads::LeafFormat format) {
  const bool mixed = format == IndexedQuads::LeafFormat::adaptive;
  const bool delta = format != IndexedQuads::LeafFormat::xyz;
  constexpr auto last = IndexedQuads::leaf_page_count - 1u;
  namespace vp = psycles::render::detail::vertex_packing;
  constexpr auto count = 4096u;
  constexpr auto page = IndexedQuads::page_size;
  constexpr auto crossing = (page - 1u) / 3u * 2u;
  static_assert(crossing + crossing / 2u == page - 1u);
  // Exercise an unaligned XYZ pair and a delta field on a nonzero page.
  const auto first = delta ? page / 2u : crossing;
  std::vector<std::uint32_t> flat(count * 6u);
  for (auto j = 0u; j < flat.size(); ++j) {
    const auto sign = delta && ((j / 48u) & 3u) != 0u ? (j % 3u) & 1u : j & 1u;
    flat[j] = (0x3f000000u + 139u * j) | (sign << 31u);
  }
  flat[1] = 0x80000000u;
  flat[2] = 0u;
  auto scene = std::make_shared<SceneData>();
  scene->device = Device{device.impl_shared()};
  scene->indexed_quads = std::make_shared<IndexedQuads>();
  auto &layout = *scene->indexed_quads;
  layout.first_slot = 1u;
  layout.leaf_format = format;
  auto alternate = flat;
  std::vector<vp::Word> dense;
  std::vector<vp::Word> encoded;
  if (delta) {
    std::vector<vp::Word> ends(count * 2u);
    for (std::size_t i = 0; i < ends.size(); ++i) {
      std::copy_n(flat.begin() + 3u * i, 3u, ends[i].begin());
    }
    vp::Stats stats;
    encoded = vp::encode_field<vp::Field::bounds, vp::Word>(ends, stats);
    require(stats.blocks == count / 8u && stats.spills && stats.spills < stats.blocks,
            "delta leaf fixture needs narrow and raw coordinates");
    require(encoded.size() == stats.blocks * 9u + stats.spills * 4u, "delta leaf size");
    if (mixed) {
      // Send adjacent lanes to different formats, including the last
      // addressable page. Exercise both sides of the actual size decision.
      require(!vp::replace_with_xyz_if_smaller_or_equal<vp::Word>(ends, encoded), "compact delta page rejected");
      for (std::size_t j = 0; j < alternate.size(); ++j) {
        alternate[j] = (flat[j] & 0x7fffffffu) | (static_cast<std::uint32_t>(j & 1u) << 31u);
        ends[j / 3u][j % 3u] = alternate[j];
      }
      vp::Stats overflow;
      dense = vp::encode_field<vp::Field::bounds, vp::Word>(ends, overflow);
      require(overflow.blocks == overflow.spills && vp::replace_with_xyz_if_smaller_or_equal<vp::Word>(ends, dense),
              "wide leaf page failed to select XYZ");
      require(dense.size() == alternate.size() / 4u, "wide page was expanded");
      layout.xyz_pages = std::uint64_t{1u} << last;
    }
  }
  scene->heap = device.create_bindless_array(IndexedQuads::heap_slots + 1u);
  const auto slot = layout.slot(IndexedQuads::leaf_bounds);
  auto head = device.create_buffer<luisa::uint4>(mixed ? dense.size() : (delta ? 1u : page));
  auto tail = device.create_buffer<luisa::uint4>(delta ? encoded.size() : flat.size() / 4u - 1u);
  scene->heap.emplace_on_update(mixed ? slot + last : slot, head);
  scene->heap.emplace_on_update(slot + 1u, tail);
  Kernel1D kernel = [&](BufferUInt4 output) noexcept {
    const UInt i = (dispatch_x() * 257u) % count;
    UInt index = first + i;
    if (mixed) { index = select(index, last * (page / 2u) + i, (i & 1u) != 0u); }
    const UInt payload = select(63u, 127u, (index & 8u) != 0u);
    const auto group = indexed::leaf_block(*scene, index);
    const auto box = indexed::read_leaf(*scene, index, payload, index & 7u, group);
    output.write(i * 2u, make_uint4(box.lo.x.as<luisa::uint>(), box.lo.y.as<luisa::uint>(),
                                    box.lo.z.as<luisa::uint>(), box.remap));
    output.write(i * 2u + 1u, make_uint4(box.hi.x.as<luisa::uint>(), box.hi.y.as<luisa::uint>(),
                                         box.hi.z.as<luisa::uint>(), 0u));
  };
  auto shader = device.compile(kernel);
  auto stream = device.create_stream();
  auto output = device.create_buffer<luisa::uint4>(2u * count);
  std::vector<std::uint32_t> result(count * 8u);
  if (delta) {
    if (mixed) { stream << head.copy_from(dense.data()); }
    stream << tail.copy_from(encoded.data());
  } else {
    stream << head.view(page - 1u, 1u).copy_from(flat.data()) << tail.copy_from(flat.data() + 4u);
  }
  stream << scene->heap.update() << shader(output).dispatch(count)
         << output.copy_to(result.data()) << synchronize();
  for (auto i = 0u; i < count; ++i) {
    const auto &expected = mixed && (i & 1u) ? alternate : flat;
    for (auto j = 0u; j < 6u; ++j) {
      require(result[8u * i + j + (j >= 3u)] == expected[6u * i + j], "indexed leaf coordinate changed");
    }
    const auto index = first + i;
    const auto remap = (index & 8u) ? (index & 7u) * 2u + 1u : 0u;
    require(result[8u * i + 3u] == remap, "indexed leaf permutation changed");
  }
}

// Each block is a different ray's candidate. Cover every eight-leaf
// mask and every tail length, with direct and reordered source quads.
// Check the full hit stream as well as an early shadow termination.
void test_indexed_leaf_mask(Device &device, bool packed) {
  using Layout = IndexedQuads;
  using Word = std::array<std::uint32_t, 4>;
  constexpr auto blocks = (256u + 64u) * 2u;
  constexpr auto stride = 65u;
  constexpr auto rays = blocks * 4u;
  auto scene = std::make_shared<SceneData>();
  scene->device = Device{device.impl_shared()};
  scene->indexed_quads = std::make_shared<Layout>();
  auto &layout = *scene->indexed_quads;
  layout.first_slot = 1u;
  layout.use_leaf_mask = true;
  if (packed) { layout.leaf_format = Layout::LeafFormat::xyz; }
  scene->heap = device.create_bindless_array(Layout::heap_slots + 1u);
  std::vector<std::array<std::uint32_t, 2>> metadata(blocks);
  std::vector<Word> indices(blocks * 64u), positions(blocks * 64u * 4u), maps(blocks * 16u + 2u);
  std::vector<std::uint32_t> bounds;
  std::vector<Word> expected(rays * stride);
  const auto bits = [](float x) { return std::bit_cast<std::uint32_t>(x); };
  for (auto b = 0u; b < blocks; ++b) {
    const auto mask = b < 512u ? b / 2u : 255u;
    const auto n = b < 512u ? 64u : (b - 512u) / 2u + 1u;
    const bool reversed = (b & 1u) != 0u;
    const auto link = b * 16u + (packed ? 0u : 1u);
    metadata[b] = {0u, packed ? quad_packing::pack_leaf_block(n, reversed, link) : n};
    for (auto l = 0u; l < 8u; ++l) {
      const bool hit = (mask & (1u << l)) != 0u;
      const auto x = hit ? 0.f : 4.f;
      bounds.insert(bounds.end(), {bits(x - 1), bits(-1), bits(1)});
      if (!packed) { bounds.push_back(reversed ? link + 1u + 2u * l : 0u); }
      bounds.insert(bounds.end(), {bits(x + 1), bits(1), bits(129)});
      if (!packed) { bounds.push_back(0u); }
      for (auto i = l * 8u; i < (l + 1u) * 8u && i < n; ++i) {
        const auto original = reversed ? n - 1u - i : i;
        const auto q = b * 64u + original;
        maps[link + i / 4u][i % 4u] = q;
        const auto v = q * 4u;
        indices[q] = {v, v + 1u, v + 2u, v + 3u};
        const auto z = bits(2.f * static_cast<float>(original + 1u));
        positions[v] = {bits(x - 1), bits(-1), z};
        positions[v + 1u] = {bits(x + 1), bits(-1), z};
        positions[v + 2u] = {bits(x + 1), bits(1), z};
        positions[v + 3u] = {bits(x - 1), bits(1), z};
        if (!hit) { continue; }
        for (auto mode = 0u; mode < 4u; ++mode) {
          const auto start = (b * 4u + mode) * stride;
          auto &count = expected[start][0];
          if (mode >= 2u && count >= 3u) { continue; }
          const auto tri = 2u * original + (mode & 1u);
          expected[start + ++count] = {tri, bits(static_cast<float>(original + 1u)),
                                       bits(mode & 1u ? .5f : .25f), bits(.25f)};
        }
      }
    }
  }
  layout.blocks = device.create_buffer<luisa::uint2>(blocks);
  auto stream = device.create_stream();
  stream << layout.blocks.copy_from(metadata.data());
  const auto bind = [&](Layout::Field field, const auto &data) {
    auto &buffer = layout.pages.emplace_back(device.create_buffer<luisa::uint4>(
        data.size() * sizeof(data[0]) / sizeof(luisa::uint4)));
    stream << buffer.copy_from(data.data());
    scene->heap.emplace_on_update(layout.slot(field), buffer);
  };
  bind(Layout::position_normal, positions);
  bind(Layout::indices, indices);
  bind(Layout::leaf_order, maps);
  bind(Layout::leaf_bounds, bounds);
  Kernel1D kernel = [&](BufferUInt4 output) noexcept {
    const UInt i = dispatch_x();
    const auto base = Layout::tag + (i >> 2u) * 128u;
    const auto y = select(-.5f, .5f, (i & 1u) != 0u);
    const auto ray = make_ray(make_float3(0.f, y, 0.f), make_float3(0.f, 0.f, 2.f), 0.f, 65.f);
    UInt count = 0u;
    indexed::visit_block(*scene, ray, base, 0u,
        [&](Expr<luisa::uint> tri, Expr<float> t, Expr<luisa::float2> bary, Bool &stop) {
          count += 1u;
          output.write(i * stride + count, make_uint4(tri, t.as<luisa::uint>(),
                       bary.x.as<luisa::uint>(), bary.y.as<luisa::uint>()));
          stop = ((i & 2u) != 0u) & (count >= 3u);
        });
    output.write(i * stride, make_uint4(count, 0u, 0u, 0u));
  };
  auto shader = device.compile(kernel);
  auto output = device.create_buffer<luisa::uint4>(expected.size());
  std::vector<Word> result(expected.size());
  stream << scene->heap.update() << output.copy_from(result.data()) << shader(output).dispatch(rays)
         << output.copy_to(result.data()) << synchronize();
  require(result == expected, "indexed leaf mask changed a hit, order, distance, barycentrics or stop");
}

void test_mapped_table_identity() {
  GeometrySceneImage image;
  auto &a = image.attributes;
  a.attributes_float4.resize(2u);
  a.points.resize(2u);
  a.curve_keys.resize(2u);
  const auto bytes = [](const auto &v) -> std::uint64_t { return v.size() * sizeof(v[0]); };
  const auto sizes = post_hit_tables(image, bytes);
  const auto one = bytes(a.curve_keys);
  const auto plan = plan_scene_access(sizes, one, 0u, 2u * one, one, true, true);
  const auto mask = plan.mapped_tables(sizes, one);
  const auto verify = [&](const auto &data) {
    const auto mapped = mapped_geometry_tables(data, mask);
    const auto &tables = data.attributes;
    require(mapped(tables.points) != mapped(tables.attributes_float4) &&
                !mapped(tables.curve_keys) && !mapped(tables.attributes_float),
            "same-size arrays did not retain distinct placement");
    for (std::size_t i = 0; i <= sizes.size(); ++i) {
      const auto single = mapped_geometry_tables(data, 1ull << i);
      const auto flags = post_hit_tables(data, single);
      for (std::size_t j = 0; j < flags.size(); ++j) {
        require(flags[j] == (i == j), "host mapping selected another field");
      }
      require(single(tables.curve_keys) == (i == sizes.size()), "curve key host bit changed");
    }
  };
  verify(image);
  const auto moved = std::move(image);
  verify(moved);
}

void test_segmented_object_storage(Device &device) {
  auto stream = device.create_stream();
  ObjectRuntime objects;
  objects.object_buffer = device.create_buffer<KernelObject>(3u);
  objects.additional_object_buffers.emplace_back(device.create_buffer<KernelObject>(3u));
  objects.additional_object_buffers.emplace_back(device.create_buffer<KernelObject>(1u));
  objects.object_flag_buffer = device.create_buffer<luisa::uint>(7u);
  require(objects.contiguous_objects() == nullptr, "exposed partial object storage");
  objects.image.objects.resize(7u);
  objects.image.object_flags.resize(7u);
  for (auto i = 0u; i < 7u; ++i) {
    auto &o = objects.image.objects[i];
    o.tfm.x.w = 1.f + i;
    o.itfm.y.w = -4.f - i;
    o.attribute_map_offset = 137u + i;
    objects.image.object_flags[i] = 10u * i;
  }
  Kernel1D read = [&](BufferFloat4 output) noexcept {
    const UInt index = dispatch_x();
    const auto o = objects.read_object(index);
    output.write(index, make_float4(o.tfm.x.w, o.itfm.y.w,
                                    cast<float>(o.attribute_map_offset),
                                    cast<float>(objects.object_flag_buffer->read(index))));
  };
  auto shader = device.compile(read);
  auto output = device.create_buffer<luisa::float4>(7u);
  std::array<luisa::float4, 7> values{};
  for (auto pass = 0u; pass < 2u; ++pass) {
    if (pass) {
      objects.image.objects[3u].tfm.x.w = -9.f;
      objects.image.objects[6u].attribute_map_offset = 5u;
      objects.image.object_flags[6u] = 4u;
    }
    objects.update_objects(stream);
    stream << shader(output).dispatch(7u)
           << output.copy_to(luisa::span{values}) << synchronize();
    for (auto i = 0u; i < values.size(); ++i) {
      const auto &o = objects.image.objects[i];
      const auto &v = values[i];
      require(v.x == o.tfm.x.w && v.y == o.itfm.y.w &&
                  v.z == o.attribute_map_offset && v.w == objects.image.object_flags[i],
              "object data or delta crossed a storage boundary incorrectly");
    }
  }
}

void test_banked_storage_shader_hash_invariance(Device &device) {
  auto stream = device.create_stream();
  auto make_banked_f32 = [&](std::size_t s0, std::size_t s1, std::size_t s2) {
    BankedSvmBuffer<float> buf;
    buf.primary = device.create_buffer<float>(s0);
    buf.additional.emplace_back(device.create_buffer<float>(s1));
    buf.additional.emplace_back(device.create_buffer<float>(s2));
    return buf;
  };
  auto b_small = make_banked_f32(3u, 3u, 1u);
  auto b_large = make_banked_f32(5u, 5u, 2u);
  Kernel1D k_small = [&](BufferFloat out) noexcept {
    out.write(dispatch_x(), b_small.read(dispatch_x()));
  };
  Kernel1D k_large = [&](BufferFloat out) noexcept {
    out.write(dispatch_x(), b_large.read(dispatch_x()));
  };
  require(k_small.function()->hash() == k_large.function()->hash(),
          "BankedSvmBuffer::read baked bank sizes into shader AST hash");

  // Verify dynamic bank boundary indexing returns exact values across all banks.
  const std::array<float, 5> p0{10.f, 11.f, 12.f, 13.f, 14.f};
  const std::array<float, 5> p1{20.f, 21.f, 22.f, 23.f, 24.f};
  const std::array<float, 2> p2{30.f, 31.f};
  auto out_buf = device.create_buffer<float>(12u);
  std::array<float, 12> got{};
  auto shader = device.compile(k_large);
  stream << b_large.primary.copy_from(p0.data())
         << b_large.additional[0].copy_from(p1.data())
         << b_large.additional[1].copy_from(p2.data())
         << shader(out_buf).dispatch(12u)
         << out_buf.copy_to(got.data())
         << synchronize();
  const std::array<float, 12> expected{
      10.f, 11.f, 12.f, 13.f, 14.f, 20.f, 21.f, 22.f, 23.f, 24.f, 30.f, 31.f};
  for (std::size_t i = 0u; i < expected.size(); ++i) {
    require(got[i] == expected[i], "BankedSvmBuffer::read dynamic bank mismatch");
  }

  auto make_objects = [&](std::size_t s0, std::size_t s1, std::size_t s2) {
    ObjectRuntime o;
    o.object_buffer = device.create_buffer<KernelObject>(s0);
    o.additional_object_buffers.emplace_back(device.create_buffer<KernelObject>(s1));
    o.additional_object_buffers.emplace_back(device.create_buffer<KernelObject>(s2));
    return o;
  };
  auto o_small = make_objects(3u, 3u, 1u);
  auto o_large = make_objects(5u, 5u, 2u);
  Kernel1D ko_small = [&](BufferUInt out) noexcept {
    out.write(dispatch_x(), o_small.read_object(dispatch_x()).attribute_map_offset);
  };
  Kernel1D ko_large = [&](BufferUInt out) noexcept {
    out.write(dispatch_x(), o_large.read_object(dispatch_x()).attribute_map_offset);
  };
  require(ko_small.function()->hash() == ko_large.function()->hash(),
          "ObjectRuntime::with_object baked bank sizes into shader AST hash");
}

[[nodiscard]] ShaderGraph named_attribute_shader(std::string_view name) {
  ShaderGraph graph;
  const auto attribute = graph.add_node(node_type::attribute, "Attribute");
  const auto emission = graph.add_node(node_type::emission, "Emission");
  require(graph.set_property(attribute, "Attribute",
                             SocketValue::string(std::string{name})) &&
              graph.connect({.node = attribute, .socket = "Color"}, emission,
                            "Color"),
          "could not build named-attribute material");
  graph.set_root(ShaderDomain::surface,
                 OutputRef{.node = emission, .socket = "Closure"});
  return graph;
}

[[nodiscard]] SceneSnapshot make_scene() {
  constexpr MaterialId material_id{1u};
  constexpr MaterialId unused_material_id{5u};
  constexpr GeometryId geometry_id{2u};
  constexpr InstanceId instance_id{3u};
  SceneSnapshot scene;
  scene.revision = 1u;
  scene.materials.emplace(
      material_id,
      MaterialDesc{.name = "Cube",
                   .shader = named_attribute_shader("later-by-shader-index"),
                   .use_bump_map_correction = false,
                   .emission_sampling = EmissionSampling::front,
                   .volume_sampling = VolumeSampling::distance,
                   .source_metadata = ::psycles::scene::MaterialSourceMetadata{.shader_index = 7u, .pass_id = 23}});
  scene.materials.emplace(
      unused_material_id,
      MaterialDesc{.name = "unused Cycles geometry slot",
                   .shader = named_attribute_shader("earlier-by-shader-index"),
                   .source_metadata = ::psycles::scene::MaterialSourceMetadata{.shader_index = 2u}});
  scene.geometries.emplace(
      geometry_id,
      TriangleMeshDesc{.name = "post-displacement triangle",
                       .positions = {{-10.0f, -10.0f, -10.0f},
                                     {-11.0f, -10.0f, -10.0f},
                                     {-10.0f, -11.0f, -10.0f}},
                       .triangles = {{0u, 1u, 2u}},
                       .material_slots = {material_id, unused_material_id},
                       .triangle_material_slots = {0u},
                       .source_metadata = ::psycles::scene::MeshSourceMetadata{.primitive_offset = 3u}});
  scene.instances.emplace(instance_id,
                          InstanceDesc{.name = "typed geometry runtime",
                                       .geometry = geometry_id,
                                       .source_metadata = ::psycles::scene::InstanceSourceMetadata{.object_index = 0u}});
  ::psycles::scene::ensure_source_metadata(scene).object_count = 1u;
  return scene;
}

[[nodiscard]] GeometryUpload make_finalized_upload() {
  GeometryUpload upload;
  upload.positions = {
      {1.0f, 2.0f, 3.0f}, {4.0f, 5.0f, 6.0f}, {7.0f, 8.0f, 9.0f}};
  upload.intersection_positions = upload.positions;
  upload.normals = {{0.0f, 0.0f, 1.0f}, {0.0f, 1.0f, 0.0f}, {1.0f, 0.0f, 0.0f}};
  upload.triangles = {{0u, 2u, 1u}};
  upload.triangle_material_slots = {0u};
  upload.triangle_smooth = {0u};
  return upload;
}

template <typename T>
[[nodiscard]] std::vector<T> download(Stream &stream, Buffer<T> &buffer) {
  std::vector<T> result(buffer.size());
  stream << buffer.copy_to(luisa::span{result}) << synchronize();
  return result;
}

template <typename T>
[[nodiscard]] std::vector<T> download(Stream &stream,
                                      BankedSvmBuffer<T> &buffer) {
  std::vector<T> result = download(stream, buffer.primary);
  for (auto &part : buffer.additional) {
    auto tail = download(stream, part);
    result.insert(result.end(), tail.begin(), tail.end());
  }
  return result;
}

void verify_attribute_map(const std::vector<AttributeMap> &actual,
                          const std::vector<AttributeMap> &expected) {
  require(actual.size() == expected.size(),
          "attribute-map device extent changed");
  for (auto i = std::size_t{}; i < expected.size(); ++i) {
    require(actual[i].id == expected[i].id &&
                actual[i].offset == expected[i].offset &&
                actual[i].element == expected[i].element &&
                actual[i].type == expected[i].type &&
                actual[i].pad == expected[i].pad,
            "typed attribute-map upload changed");
  }
}

void verify_kernel_object_shader_view(Device &device, Stream &stream,
                                      Buffer<KernelObject> &object_buffer,
                                      const KernelObject &expected) {
  // A raw copy only proves the host-side buffer extent. Read one value from
  // every scalar-width/layout class through the DSL so this test also guards
  // KernelObject reflection and native backend field addressing.
  Kernel1D inspect = [](BufferVar<KernelObject> objects,
                        BufferFloat4 float_fields, BufferUInt4 integer_fields,
                        BufferULong wide_fields) noexcept {
    const auto object = objects.read(0u);
    float_fields.write(0u, make_float4(object.tfm.x.x, object.tfm.y.w,
                                       object.color.z, object.ao_distance));
    integer_fields.write(0u, make_uint4(cast<uint>(object.num_geom_steps),
                                        cast<uint>(object.numverts),
                                        object.visibility,
                                        cast<uint>(object.primitive_type)));
    wide_fields.write(0u, cast<luisa::ulong>(object.light_set_membership));
    wide_fields.write(1u, cast<luisa::ulong>(object.shadow_set_membership));
  };

  auto float_buffer = device.create_buffer<luisa::float4>(1u);
  auto integer_buffer = device.create_buffer<luisa::uint4>(1u);
  auto wide_buffer = device.create_buffer<luisa::ulong>(2u);
  auto shader = device.compile(inspect);
  auto probe = expected;
  probe.tfm.x.x = 1.25f;
  probe.tfm.y.w = -2.5f;
  probe.color.z = 0.75f;
  probe.ao_distance = 0.625f;
  probe.num_geom_steps = 0x4321u;
  probe.numverts = 0x01234567;
  probe.visibility = 0x89abcdefu;
  probe.primitive_type = 0x76543210;
  probe.light_set_membership = 0x1020304050607080ull;
  probe.shadow_set_membership = 0x8172635445362718ull;
  const std::array probe_records{probe};
  std::array<luisa::float4, 1u> float_fields{};
  std::array<luisa::uint4, 1u> integer_fields{};
  std::array<luisa::ulong, 2u> wide_fields{};
  stream << object_buffer.copy_from(luisa::span{probe_records})
         << shader(object_buffer, float_buffer, integer_buffer, wide_buffer)
                .dispatch(1u)
         << float_buffer.copy_to(luisa::span{float_fields})
         << integer_buffer.copy_to(luisa::span{integer_fields})
         << wide_buffer.copy_to(luisa::span{wide_fields}) << synchronize();

  require(float_fields[0u].x == probe.tfm.x.x &&
              float_fields[0u].y == probe.tfm.y.w &&
              float_fields[0u].z == probe.color.z &&
              float_fields[0u].w == probe.ao_distance,
          "device KernelObject float/nested-transform view changed");
  require(integer_fields[0u].x == probe.num_geom_steps &&
              integer_fields[0u].y ==
                  static_cast<std::uint32_t>(probe.numverts) &&
              integer_fields[0u].z == probe.visibility &&
              integer_fields[0u].w ==
                  static_cast<std::uint32_t>(probe.primitive_type),
          "device KernelObject 16/32-bit field view changed");
  require(wide_fields[0u] == probe.light_set_membership &&
              wide_fields[1u] == probe.shadow_set_membership,
          "device KernelObject 64-bit field view changed");
}

void verify_kernel_shader_device_view(
    Device &device, Stream &stream, Buffer<KernelShader> &shader_buffer,
    const KernelShader &expected, std::uint32_t shader_index) {
  // Exercise every KernelShader field through typed dynamic indexing. This
  // guards both host upload and backend-native reflection/layout lowering.
  Kernel1D inspect = [](BufferVar<KernelShader> shaders, UInt index,
                        BufferFloat4 float_fields,
                        BufferUInt4 integer_fields) noexcept {
    const auto shader = shaders.read(index);
    float_fields.write(
        0u, make_float4(shader.constant_emission.x,
                        shader.constant_emission.y,
                        shader.constant_emission.z, shader.cryptomatte_id));
    integer_fields.write(
        0u, make_uint4(cast<uint>(shader.flags), cast<uint>(shader.pass_id),
                       cast<uint>(shader.pad2), cast<uint>(shader.pad3)));

    const auto hole = shaders.read(0u);
    float_fields.write(
        1u, make_float4(hole.constant_emission.x, hole.constant_emission.y,
                        hole.constant_emission.z, hole.cryptomatte_id));
    integer_fields.write(
        1u, make_uint4(cast<uint>(hole.flags), cast<uint>(hole.pass_id),
                       cast<uint>(hole.pad2), cast<uint>(hole.pad3)));
  };

  auto float_buffer = device.create_buffer<luisa::float4>(2u);
  auto integer_buffer = device.create_buffer<luisa::uint4>(2u);
  auto shader = device.compile(inspect);
  std::array<luisa::float4, 2u> float_fields{};
  std::array<luisa::uint4, 2u> integer_fields{};
  stream << shader(shader_buffer, shader_index, float_buffer, integer_buffer)
                .dispatch(1u)
         << float_buffer.copy_to(luisa::span{float_fields})
         << integer_buffer.copy_to(luisa::span{integer_fields})
         << synchronize();

  require(float_fields[0u].x == expected.constant_emission.x &&
              float_fields[0u].y == expected.constant_emission.y &&
              float_fields[0u].z == expected.constant_emission.z &&
              std::bit_cast<std::uint32_t>(float_fields[0u].w) ==
                  std::bit_cast<std::uint32_t>(expected.cryptomatte_id),
          "device KernelShader floating-point view changed");
  require(integer_fields[0u].x ==
                  std::bit_cast<std::uint32_t>(expected.flags) &&
              integer_fields[0u].y ==
                  std::bit_cast<std::uint32_t>(expected.pass_id) &&
              integer_fields[0u].z ==
                  std::bit_cast<std::uint32_t>(expected.pad2) &&
              integer_fields[0u].w ==
                  std::bit_cast<std::uint32_t>(expected.pad3),
          "device KernelShader integer view changed");
  require(float_fields[1u].x == 0.0f && float_fields[1u].y == 0.0f &&
              float_fields[1u].z == 0.0f && float_fields[1u].w == 0.0f &&
              integer_fields[1u].x == 0u && integer_fields[1u].y == 0u &&
              integer_fields[1u].z == 0u && integer_fields[1u].w == 0u,
          "device KernelShader hole is not byte-zero");
}

void test_runtime(Device &device) {
  constexpr GeometryId geometry_id{2u};
  auto scene = std::make_shared<SceneData>();
  scene->device = Device{device.impl_shared()};
  const auto snapshot = make_scene();

  std::string diagnostic;
  scene->shader_runtime = build_shader_runtime(scene, snapshot, diagnostic);
  require(scene->shader_runtime != nullptr, diagnostic);
  const auto shader_features = scene->shader_runtime->compilation.kernel_features |
                               kernel_feature_path_tracing;
  require(scene->shader_runtime->kernel_features == shader_features,
          "runtime dropped shader-owned Cycles kernel features");
  const auto &named_attributes =
      scene->shader_runtime->compilation.named_attributes;
  require(named_attributes.size() == 2u &&
              named_attributes[0u].first == "earlier-by-shader-index" &&
              named_attributes[0u].second == ATTR_STD_NUM &&
              named_attributes[1u].first == "later-by-shader-index" &&
              named_attributes[1u].second == ATTR_STD_NUM + 1u,
          "Cycles shader-table resource identity ignored source shader order");
  require(scene->shader_runtime->kernel_shader_buffer.has_value() &&
              scene->shader_runtime->compilation.kernel_shaders.size() == 8u,
          "runtime did not allocate the dense typed KernelShader image");
  const auto &kernel_shader =
      scene->shader_runtime->compilation.kernel_shaders[7u];
  require(kernel_shader.constant_emission.x == 1.0f &&
              kernel_shader.constant_emission.y == 1.0f &&
              kernel_shader.constant_emission.z == 1.0f &&
              std::bit_cast<std::uint32_t>(kernel_shader.cryptomatte_id) ==
                  0xa8fce865u &&
              std::bit_cast<std::uint32_t>(kernel_shader.flags) ==
                  static_cast<std::uint32_t>(SD_MIS_FRONT |
                                             SD_HAS_EMISSION) &&
              kernel_shader.pass_id == 23,
          "runtime KernelShader host image differs from Cycles metadata");

  const std::array uploads{make_finalized_upload()};
  const std::map<GeometryId, std::uint32_t> resources{{geometry_id, 0u}};
  const std::map<GeometryId, std::uint32_t> primitive_offsets{
      {geometry_id, 3u}};
  const std::map<GeometryId, std::uint32_t> no_curve_offsets;
  const auto intersection_plans =
      build_instance_intersection_plan(snapshot, {});

  const std::map<GeometryId, std::uint32_t> missing_offsets;
  require(!finalize_shader_scene(
              scene, snapshot, intersection_plans, uploads, resources,
              missing_offsets, no_curve_offsets, diagnostic) &&
              scene->shader_runtime->geometry == nullptr &&
              scene->shader_runtime->objects == nullptr &&
              scene->shader_runtime->kernel_features == shader_features,
          "rejected scene transaction installed a partial runtime");
  require(finalize_shader_scene(
              scene, snapshot, intersection_plans, uploads, resources,
              primitive_offsets, no_curve_offsets, diagnostic),
          diagnostic);
  auto *const installed_geometry = scene->shader_runtime->geometry.get();
  auto *const installed_objects = scene->shader_runtime->objects.get();
  require(installed_geometry != nullptr && installed_geometry->image.valid &&
              installed_objects != nullptr && installed_objects->image.valid &&
              scene->shader_runtime->kernel_features == shader_features,
          "valid geometry/object transaction was not installed");
  require(!finalize_shader_scene(
              scene, snapshot, intersection_plans, uploads, resources,
              primitive_offsets, no_curve_offsets, diagnostic) &&
              scene->shader_runtime->geometry.get() == installed_geometry &&
              scene->shader_runtime->objects.get() == installed_objects,
          "duplicate finalization replaced the installed transaction");

  auto stream = device.create_stream();
  upload_shader_runtime(stream, *scene->shader_runtime);
  upload_shader_scene(stream, *scene->shader_runtime);
  auto &kernel_shader_buffer = *scene->shader_runtime->kernel_shader_buffer;
  const auto kernel_shader_records = download(stream, kernel_shader_buffer);
  require(kernel_shader_records.size() ==
                  scene->shader_runtime->compilation.kernel_shaders.size() &&
              std::memcmp(
                  kernel_shader_records.data(),
                  scene->shader_runtime->compilation.kernel_shaders.data(),
                  kernel_shader_records.size() * sizeof(KernelShader)) == 0,
          "typed KernelShader upload changed the host image");
  verify_kernel_shader_device_view(device, stream, kernel_shader_buffer,
                                   kernel_shader, 7u);
  auto &geometry = *scene->shader_runtime->geometry;
  const auto attribute_map = download(stream, geometry.attribute_map_buffer);
  const auto attribute_float =
      download(stream, geometry.attribute_float_buffer);
  const auto attribute_float2 =
      download(stream, geometry.attribute_float2_buffer);
  const auto attribute_float3 =
      download(stream, geometry.attribute_float3_buffer);
  const auto attribute_float4 =
      download(stream, geometry.attribute_float4_buffer);
  const auto attribute_uchar4 =
      download(stream, geometry.attribute_uchar4_buffer);
  const auto attribute_normal =
      download(stream, geometry.attribute_normal_buffer);
  const auto triangle_vertices =
      download(stream, geometry.triangle_vertex_buffer);
  const auto curve_keys = download(stream, geometry.curve_key_buffer);
  const auto points = download(stream, geometry.point_buffer);
  const auto triangle_indices =
      download(stream, geometry.triangle_index_buffer);
  const auto triangle_shaders =
      download(stream, geometry.triangle_shader_buffer);
  const auto curves = download(stream, geometry.curve_buffer);
  auto &objects = *scene->shader_runtime->objects;
  const auto object_records = download(stream, objects.object_buffer);
  const auto object_flags = download(stream, objects.object_flag_buffer);

  const auto &image = geometry.image;
  verify_attribute_map(attribute_map, image.attributes.attribute_map);
  require(triangle_vertices.size() == 3u && triangle_vertices[0u].x == 1.0f &&
              triangle_vertices[2u].z == 9.0f,
          "typed triangle-vertex upload did not use finalized positions");
  require(attribute_normal.size() == 3u &&
              attribute_normal[0u].value ==
                  image.attributes.attributes_normal[0u].value &&
              attribute_normal[2u].value ==
                  image.attributes.attributes_normal[2u].value,
          "typed packed-normal upload changed");
  require(triangle_indices.size() == 4u && triangle_indices[3u].x == 0u &&
              triangle_indices[3u].y == 2u && triangle_indices[3u].z == 1u,
          "global typed triangle-index upload changed");
  require(triangle_shaders.size() == 4u &&
              triangle_shaders[3u] ==
                  psycles::render::shaders::identity::surface(7u, false),
          "global typed tri_shader upload changed");

  require(
      attribute_float.size() == 1u && attribute_float[0u] == 0.0f &&
          attribute_float2.size() == 1u && attribute_float2[0u].x == 0.0f &&
          attribute_float2[0u].y == 0.0f && attribute_float3.size() == 1u &&
          attribute_float3[0u].x == 0.0f && attribute_float3[0u].y == 0.0f &&
          attribute_float3[0u].z == 0.0f && attribute_float4.size() == 1u &&
          attribute_float4[0u].x == 0.0f && attribute_float4[0u].y == 0.0f &&
          attribute_float4[0u].z == 0.0f && attribute_float4[0u].w == 0.0f &&
          attribute_uchar4.size() == 1u && attribute_uchar4[0u].x == 0u &&
          attribute_uchar4[0u].y == 0u && attribute_uchar4[0u].z == 0u &&
          attribute_uchar4[0u].w == 0u && curve_keys.size() == 1u &&
          curve_keys[0u].x == 0.0f && points.size() == 1u &&
          points[0u].x == 0.0f && curves.size() == 1u &&
          curves[0u].shader_id == 0 && curves[0u].first_key == 0 &&
          curves[0u].num_keys == 0 && curves[0u].type == 0,
      "empty semantic arrays did not upload unreachable zero sentinels");

  require(object_records.size() == objects.image.objects.size() &&
              object_flags == objects.image.object_flags &&
              std::memcmp(object_records.data(), objects.image.objects.data(),
                          object_records.size() * sizeof(KernelObject)) == 0,
          "typed KernelObject/object_flag upload changed the host image");
  require(object_records.size() == 1u && object_records[0u].numverts == 3 &&
              object_records[0u].numprims == 1 &&
              object_records[0u].primitive_type == PRIMITIVE_TRIANGLE &&
              (object_flags[0u] & SD_OBJECT_TRANSFORM_APPLIED) != 0u,
          "runtime object image did not retain finalized mesh state");
  verify_kernel_object_shader_view(device, stream, objects.object_buffer,
                                   objects.image.objects[0u]);

  // Emulate a table initialized directly in mapped storage. The upload
  // must preserve it while still restoring an unrelated device buffer.
  auto &g = *installed_geometry;
  const auto tables = post_hit_tables(g.image, [](const auto &v) -> const void * { return &v; });
  const auto pos = std::find(tables.begin(), tables.end(), &g.image.triangle_shaders);
  require(pos != tables.end(), "shader table is not in the geometry plan");
  g.host_mapped_tables = 1ull << (pos - tables.begin());
  const std::vector<luisa::uint> sentinel(4u, 0x17197b81u);
  const std::vector<packed_uint3> empty(4u);
  stream << g.triangle_shader_buffer.primary.copy_from(sentinel.data())
         << g.triangle_index_buffer.primary.copy_from(empty.data()) << synchronize();
  upload_shader_scene(stream, *scene->shader_runtime);
  const auto restored = download(stream, g.triangle_index_buffer);
  require(download(stream, g.triangle_shader_buffer) == sentinel &&
              restored[3u].y == 2u && restored[3u].z == 1u,
          "geometry upload ignored the stored per-table placement");
}

void test_geometry_feature_projection(Device &device) {
  // Cycles scene.cpp::update_kernel_features visits Object::get_geometry(),
  // not every Geometry datablock. An unused curve must not keep hair paths
  // alive in a scene's JIT specialization.
  for (const auto shape : {CurveShape::ribbon, CurveShape::thick,
                           CurveShape::thick_linear}) {
    for (const auto instanced : {false, true}) {
      auto snapshot = make_scene();
      constexpr GeometryId curve_id{6u};
      snapshot.curve_geometries.emplace(
          curve_id,
          CurveGeometryDesc{.name = "feature-mask curve",
                             .shape = shape,
                             .keys = {{0.0f, 0.0f, 0.0f, 0.1f},
                                      {0.0f, 0.0f, 1.0f, 0.1f}},
                             .curve_first_key = {0u},
                             .material_slots = {MaterialId{1u}},
                             .curve_material_slots = {0u},
                             .source_metadata = ::psycles::scene::CurveSourceMetadata{.curve_offset = 0u, .segment_offset = 0u}});
      if (instanced) {
        snapshot.instances.emplace(
            InstanceId{7u}, InstanceDesc{.geometry = curve_id, .source_metadata = ::psycles::scene::InstanceSourceMetadata{.object_index = 1u}});
        ::psycles::scene::ensure_source_metadata(snapshot).object_count = 2u;
      }
      auto scene = std::make_shared<SceneData>();
      scene->device = Device{device.impl_shared()};
      std::string diagnostic;
      scene->shader_runtime = build_shader_runtime(scene, snapshot, diagnostic);
      require(scene->shader_runtime != nullptr, diagnostic);
      const auto before = scene->shader_runtime->compilation.kernel_features |
                           kernel_feature_path_tracing;
      require(scene->shader_runtime->kernel_features == before,
              "geometry feature published before scene finalization");
      const std::array uploads{make_finalized_upload()};
      const std::map<GeometryId, std::uint32_t> resources{{GeometryId{2u}, 0u}};
      const std::map<GeometryId, std::uint32_t> triangle_offsets{
          {GeometryId{2u}, 3u}};
      const std::map<GeometryId, std::uint32_t> curve_offsets{{curve_id, 0u}};
      const auto plans = build_instance_intersection_plan(snapshot, {});
      require(finalize_shader_scene(
                  scene, snapshot, plans, uploads, resources,
                  triangle_offsets, curve_offsets, diagnostic),
              diagnostic);
      const auto geometry_feature =
          !instanced ? 0u
          : shape == CurveShape::ribbon ? kernel_feature_hair_ribbon
                                       : kernel_feature_hair_thick;
      require(scene->shader_runtime->kernel_features == (before | geometry_feature),
              "runtime JIT mask differs from Cycles instanced hair features");
    }
  }
}

} // namespace

int main(int argc, char **argv) {
  const auto backend = std::string_view{argc > 1 ? argv[1] : "fallback"};
  Context context{argv[0]};
  auto device = context.create_device(backend);
  test_packed_shader_indices(device);
  test_packed_vertices(device, false);
  test_packed_vertices(device, true);
  test_packed_leaf_bounds(device, IndexedQuads::LeafFormat::xyz);
  test_packed_leaf_bounds(device, IndexedQuads::LeafFormat::delta);
  test_packed_leaf_bounds(device, IndexedQuads::LeafFormat::adaptive);
  test_indexed_leaf_mask(device, false);
  test_indexed_leaf_mask(device, true);
  test_mapped_table_identity();
  test_segmented_object_storage(device);
  test_banked_storage_shader_hash_invariance(device);
  test_runtime(device);
  test_geometry_feature_projection(device);
  return EXIT_SUCCESS;
}
