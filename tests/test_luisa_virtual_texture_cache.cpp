#include "vt_cache_fixture.h"

namespace psycles::test_support::vt_cache {

void test_victim_selection() {
  // Crossing the guaranteed admission floor requires priorities, even by
  // one record. Secondary demand also needs partner hints from other pools.
  static_assert(!vt_sync_needs_source_hints(true, 120u, false, false, 20u, 0u));
  static_assert(vt_sync_needs_source_hints(true, 120u, false, false, 21u, 0u));
  static_assert(!vt_sync_needs_source_hints(true, 120u, true, false, 30u, 0u));
  static_assert(vt_sync_needs_source_hints(true, 120u, true, false, 31u, 0u));
  static_assert(!vt_sync_needs_source_hints(true, 120u, true, true, 99u, 0u));
  static_assert(vt_sync_needs_source_hints(true, 1u, true, false, 0u, 1u));
  static_assert(!vt_sync_needs_source_hints(false, 1u, false, false, 4u, 17u));
  static_assert(vt_rank_workers(131071u, 8u, nullptr) == 1u);
  static_assert(vt_rank_workers(131072u, 8u, nullptr) == 2u);
  static_assert(vt_rank_workers(524288u, 3u, nullptr) == 3u);
  static_assert(vt_rank_workers(524288u, 16u, nullptr) == 4u);
  static_assert(vt_rank_workers(524288u, 16u, "0") == 1u);
  using Slot = VtVictimSelection::Slot;
  using Key = std::array<std::uint64_t, 6>;
  // Independent full sort. Vary the final budget after collecting candidates
  // and reuse scratch across empty, cold, protected and auxiliary batches.
  auto key = [](const Slot &v) -> Key {
    switch (v.tier) {
    case 0u: return {0u, v.slot};
    case 1u: return {1u, v.last_hit_wf, v.hotness, v.initial_demand, v.slot};
    case 2u: return {2u, v.hotness, v.last_hit_wf, v.load_seq, v.initial_demand, v.slot};
    case 3u: return {3u, v.load_seq, v.hotness, v.initial_demand, v.slot};
    default: return {4u, v.load_seq, v.slot};
    }
  };
  std::uint32_t state = 1729u;
  auto rnd = [&](std::uint32_t n) {
    state = state * 1664525u + 1013904223u;
    return (state >> 8u) % n;
  };
  VtVictimSelection selection;
  std::array<VtVictimSelection, 4> parts;
  std::vector<std::uint32_t> chosen, merged, expected;
  std::vector<Slot> candidates;
  std::vector<Slot *> hot;
  for (auto batch = 0u; batch < 2048u; ++batch) {
    const bool aux = rnd(2u) != 0u;
    const auto cap = 1u + rnd(127u);
    const auto upper = 1u + rnd(cap);
    const auto budget = rnd(upper + 1u);
    candidates.clear();
    hot.clear();
    selection.begin_batch(upper);
    std::uint32_t safe = 0u;
    for (auto i = 0u; i < cap; ++i) {
      if (rnd(7u) == 0u) { continue; } // Ineligible slots never enter selection.
      Slot v{};
      v.slot = i;
      v.tier = static_cast<std::uint8_t>(rnd(5u));
      v.hotness = rnd(16u);
      v.initial_demand = rnd(7u);
      v.last_hit_wf = rnd(6u);
      v.load_seq = rnd(8u);
      safe += v.tier <= 1u;
      candidates.push_back(v);
      selection.add(v);
    }
    require(selection.count() == candidates.size() && selection.safe_count() == safe,
            "VT safe or total victim count");
    auto promote = [aux](auto slot) { return !aux && slot % 3u == 1u; };
    selection.choose(chosen, budget, cap, 5u, aux, promote);
    for (auto &part : parts) { part.begin_range(upper, cap, 5u); }
    for (const auto &slot : candidates) { parts[slot.slot * parts.size() / cap].add<true>(slot); }
    for (std::size_t i = 1u; i < parts.size(); ++i) { parts[0].append_range(parts[i]); }
    require(parts[0].safe_count() == safe && parts[0].count() == candidates.size(),
            "VT parallel classification changed the admission budget");
    parts[0].choose(merged, budget, cap, 5u, aux, promote);
    if (!aux) {
      for (auto &v : candidates) {
        if (v.tier >= 2u && v.hotness >= 3u && v.last_hit_wf >= 3u) { hot.push_back(&v); }
      }
      auto hot_key = [](const Slot *v) -> Key {
        return {v->hotness, v->last_hit_wf, v->initial_demand, v->load_seq, v->slot};
      };
      std::sort(hot.begin(), hot.end(), [&](auto a, auto b) { return hot_key(a) > hot_key(b); });
      for (auto i = 0u; i < hot.size() && i < cap / 4u; ++i) { hot[i]->tier = 4u; }
    }
    for (auto &v : candidates) {
      if (v.tier == 3u && promote(v.slot)) { v.tier = 4u; }
    }
    std::sort(candidates.begin(), candidates.end(),
              [&](const Slot &a, const Slot &b) { return key(a) < key(b); });
    expected.clear();
    for (auto i = 0u; i < candidates.size() && i < budget; ++i) { expected.push_back(candidates[i].slot); }
    std::sort(chosen.begin(), chosen.end());
    std::sort(expected.begin(), expected.end());
    std::sort(merged.begin(), merged.end());
    require(chosen == expected && merged == expected, "VT admission selected different victims");
  }

  // Spill in any range, including after earlier ranges used compact keys.
  // Large capacity does not require physically allocating the entire pool.
  constexpr auto largest = std::numeric_limits<std::uint64_t>::max();
  for (auto wave : std::array<std::uint64_t, 4>{0u, 1023u, 1ull << 31u, largest}) {
    for (auto spill = 0u; spill < 5u; ++spill) {
      const auto cap = spill == 4u ? UINT32_MAX : 13u;
      for (auto &part : parts) { part.begin_range(12u, cap, wave); }
      selection.begin_batch(12u);
      for (std::uint32_t i = 0; i < 12u; ++i) {
        const auto r = i / 3u;
        const auto slot = i == 11u ? cap - 1u : i;
        Slot v{slot, 1u, i % 2u ? 32u : 0u, i % 5u, wave, largest - i};
        if (r == spill && i % 3u == 1u) {
          if (spill == 1u) { v.hotness = 64u; }
          else if (spill == 2u) { v.last_hit_wf = largest; }
          else { v.initial_demand = UINT32_MAX; }
        }
        selection.add(v);
        parts[r].add<true>(v);
      }
      for (std::size_t i = 1; i < parts.size(); ++i) { parts[0].append_range(parts[i]); }
      for (auto n = 1u; n <= 12u; ++n) {
        const auto never = [](auto) { return false; };
        selection.choose(chosen, n, cap, wave, true, never);
        parts[0].choose(merged, n, cap, wave, true, never);
        std::sort(chosen.begin(), chosen.end());
        std::sort(merged.begin(), merged.end());
        require(chosen == merged, "VT compact keys lost bits or changed a cold victim on spill");
      }
    }
  }
}

void test_auxiliary_demand_pairs() {
  require(vt_aux_pair_words(2u, "1") == 0u && vt_aux_pair_words(3u, "1") == 3u &&
              vt_aux_pair_words(4096u, "0") == 0u &&
              vt_aux_pair_words(4096u, "1") == 129u,
          "Auxiliary demand scratch must fit the original allocation");
  constexpr auto large = 1u << 20u;
  require(vt_aux_pair_words(large - 1u, nullptr) == 0u &&
              vt_aux_pair_words(large, nullptr) == 32769u &&
              vt_aux_pair_words(large, "auto") == vt_aux_pair_words(large, "1") &&
              vt_aux_pair_words(large, "0") == 0u &&
              vt_aux_pair_words(large, "invalid") == 0u &&
              vt_aux_pair_words(UINT32_MAX, nullptr) < UINT32_MAX / 16u,
          "Auxiliary demand automatic readback threshold or override changed");
  VtAuxPairs scratch;
  using Entry = std::pair<std::uint32_t, std::uint32_t>;
  // GPU appends can arrive in any order. Include a secondary-only miss
  // below the first counted page and stale bits beyond the image.
  constexpr std::uint32_t pages = 67u;
  std::array<std::uint32_t, pages> dense{};
  const std::array bits{0x80000009u, 0xc0000001u, 0xfffffffdu};
  const std::array packed{4u, 66u, 0x80000002u, 32u, 6u, 3u, 1u, 33u, 2u};
  const std::vector<Entry> expected{
      {3u, 1u}, {32u, 6u}, {33u, 2u}, {66u, 0x80000002u},
      {0u, 1u}, {31u, 1u}, {62u, 1u}, {63u, 1u}, {64u, 1u}};
  for (std::size_t i = 0u; i < packed[0]; ++i) {
    dense[packed[2u * i + 1u]] = packed[2u * i + 2u];
  }
  const auto check = [&](const VtAuxPairs *pairs, const auto &reference) {
    std::vector<Entry> actual;
    vt_visit_aux_demand(pages, pairs == nullptr ? dense.data() : nullptr, pairs, bits,
                        [&](auto page, auto n) { actual.emplace_back(page, n); });
    require(actual == reference, "Auxiliary miss count, ordering or secondary merge changed");
  };
  require(scratch.prepare(packed), "Exact fit in auxiliary demand scratch was rejected");
  check(&scratch, expected);
  require(!scratch.prepare(std::span{packed}.first(8u)) && scratch.entries.empty(),
          "Truncated auxiliary demand must retry using the full source");
  check(nullptr, expected);
  const std::array<std::uint32_t, 3u> empty{0u, 5u, 77u};
  require(scratch.prepare(empty), "Zero-count auxiliary demand should ignore stale payload");
  check(&scratch, std::vector<Entry>{{0u, 1u}, {3u, 1u}, {31u, 1u}, {32u, 1u},
                                     {62u, 1u}, {63u, 1u}, {64u, 1u}, {66u, 1u}});
}

void test_wavefront_demand_ids() {
  require(vt_demand_id_limit(4096u, "0") == 0u &&
              vt_demand_id_limit(4096u, "1") == 4096u &&
              vt_demand_id_limit(4096u, nullptr) < 4096u &&
              vt_demand_id_limit(4096u, nullptr) > 0u,
          "VT demand routing must retain the histogram capacity bound");
  VtDemandIds scratch;
  // Reuse scratch across the small-sort and radix paths, an empty batch,
  // high-byte IDs, repeated requests, and a partially used final bit word.
  for (const auto count : {129u, 0u, 1u, 128u, 4097u, 7u}) {
    constexpr std::uint32_t pages = 67u;
    std::vector<std::uint32_t> ids;
    std::array<std::uint32_t, pages> hist{};
    for (std::uint32_t i = 0u; i < count; ++i) {
      constexpr std::uint32_t src[] = {
          66u, 32u, 32u, 0u, ~0u, 8u, 67u, 31u, 0x80000020u, 32u};
      const auto page = src[i % std::size(src)];
      ids.push_back(page);
      if (page < pages) { ++hist[page]; }
    }
    const auto ordered = scratch.prepare(ids.data(), count);
    for (const bool secondary : {true, false}) {
      const std::array<std::uint32_t, 3> bits{0x80000002u, 3u, 0xfffffffeu};
      std::uint32_t next = 0u;
      const auto bit = [&](auto i) {
        return secondary && ((bits[i / 32u] >> (i % 32u)) & 1u) != 0u;
      };
      const auto skip_empty = [&] {
        while (next < pages && hist[next] == 0u && !bit(next)) { ++next; }
      };
      vt_visit_demand_ids(ordered, pages, {bits.data(), secondary ? bits.size() : 0u},
                          [&](auto id, auto primary, bool set) {
                            skip_empty();
                            require(next < pages && id == next && hist[next] == primary &&
                                        bit(next) == set,
                                    "VT demand count, secondary flag or order changed");
                            ++next;
                          });
      skip_empty();
      require(next == pages, "VT dropped a primary or secondary page");
    }
  }
}

void test_auxiliary_demand_overflow(Device &device, Stream &stream) {
  // This entry runs in its own test process. Pack at most one distinct page
  // per collection and force both forms of readback on the same allocation.
#ifdef _WIN32
  const auto error = _putenv_s("PSYCLES_VT_AUX_PAIRS", "1");
#else
  const auto error = setenv("PSYCLES_VT_AUX_PAIRS", "1", 1);
#endif
  require(error == 0, "failed to enable packed auxiliary demand");
  constexpr std::uint32_t w = 256u, h = 128u;
  std::vector<std::uint8_t> pixels(w * h * 4u, 127u);
  const auto data = encode_png_rgba8(w, h, pixels);
  const auto info = probe_scene_image_info(data, "pages.png");
  require(info.has_value(), "auxiliary page image probe failed");
  const std::vector<VtProbedSceneImage> images{
      VtProbedSceneImage{.id = ImageId{1u}, .name = "pages.png",
                         .encoded_data = data, .alpha_type = ImageAlphaType::straight,
                         .color_space = ImageColorSpace::data, .probed = *info}};
  using namespace compiler::svm;
  const std::vector<ImageBinding> handles{
      {.resource_id = 1u, .interpolation = ImageInterpolation::closest, .extension = ImageExtension::repeat}};
  std::vector<ImageBindingGpu> gpu_bindings{
      make_image_binding(0u, handles[0].interpolation, handles[0].extension)};
  const VirtualTextureCacheOptions options{
      .enabled = true, .gpu_cache_budget_bytes = 8ull << 20u, .physical_tile_size = 64u};
  auto vt = VirtualTextureCache::create(device, stream, options, images, handles, gpu_bindings);
  const auto pages = vt->stats().byte4_virtual_pages;
  require(pages >= 5u && vt_aux_pair_words(pages, "1") == 3u,
          "unexpected capacity in auxiliary recovery test");
  auto request = device.compile<1>([&](UInt start, UInt count) noexcept {
    vt->record_aux_miss(start + dispatch_x() % count);
  });
  // Duplicate page requests from two outstanding dispatches, no secondary
  // bits. Recover the complete primary list even on overflow.
  stream << request(0u, 2u).dispatch(17u) << request(2u, 2u).dispatch(15u);
  vt->service_aux_misses(stream);
  stream << synchronize();
  require(vt->stats().tiles_loaded == 4u, "auxiliary overflow lost a page");
  stream << request(4u, 1u).dispatch(31u);
  vt->service_aux_misses(stream);
  stream << synchronize();
  require(vt->stats().tiles_loaded == 5u, "single-page demand after overflow was lost");
  vt->service_aux_misses(stream);
  stream << synchronize();
  const auto stats = vt->stats_json();
  require(vt->stats().tiles_loaded == 5u &&
              stats.find("\"aux_pair_overflows\":1,") != std::string::npos &&
              stats.find("\"aux_pair_collects\":2,") != std::string::npos &&
              stats.find("\"aux_pair_pages\":1,") != std::string::npos,
          "auxiliary retry lost counts or retained stale pairs");
  std::cout << "[PASS] VT auxiliary readback, overflow recovery, exact fit and empty batch\n";
}

// A page can occupy a different atlas slot after a cache miss. Moving it
// must not change a material's transparency threshold. Exercise both axes
// around interpolation boundaries using two distinct images with the same
// texels in the sampled footprint.
void test_transfer_views(Device &device, Stream &stream) {
  using namespace compiler::svm;
  constexpr unsigned side = 128u;
  std::vector<std::uint8_t> pixels(side * side * 4u, 255u);
  for (unsigned i = 0; i < side * side; ++i) {
    pixels[4u * i] = (i % side < side / 2u) ? 0u : 255u;
    pixels[4u * i + 1u] = 128u;
  }
  const auto bytes = encode_png_rgba8(side, side, pixels);
  const auto info = probe_scene_image_info(bytes, "filter.png");
  require(info.has_value(), "transfer test PNG probe");
  const std::vector<VtProbedSceneImage> images{
      {.id = ImageId{1u}, .name = "color.png", .encoded_data = bytes,
       .alpha_type = ImageAlphaType::channel_packed,
       .color_space = ImageColorSpace::srgb_linear_filter, .probed = *info},
      {.id = ImageId{2u}, .name = "data.png", .encoded_data = bytes,
       .alpha_type = ImageAlphaType::channel_packed,
       .color_space = ImageColorSpace::data, .probed = *info}};
  const std::vector<ImageBinding> handles{
      {.resource_id = 1u, .interpolation = ImageInterpolation::linear,
       .extension = ImageExtension::repeat},
      {.resource_id = 2u, .interpolation = ImageInterpolation::linear,
       .extension = ImageExtension::repeat}};
  for (bool compressed : {false, true}) {
    std::vector<ImageBindingGpu> bindings;
    for (unsigned i = 0; i != 2u; ++i) {
      bindings.push_back(make_image_binding(
          i, handles[i].interpolation, handles[i].extension));
    }
    VirtualTextureCacheOptions options{
        .enabled = true, .gpu_cache_budget_bytes = 4ull << 20u, .physical_tile_size = 64u};
    options.compression_mode = compressed ? VirtualTextureCompressionMode::bc7
                                          : VirtualTextureCompressionMode::off;
    auto vt = VirtualTextureCache::create(device, stream, options, images, handles, bindings);
    auto result = device.create_buffer<luisa::float4>(1u);
    auto missing = device.create_buffer<luisa::uint>(1u);
    auto sample = device.compile<1>([&](BufferVar<luisa::float4> dst,
                                       BufferVar<luisa::uint> miss) noexcept {
      UInt ma = vt_invalid_page, mb = vt_invalid_page;
      const auto a = vt->sample_2d_const(0u, make_float2(.5f), &ma);
      const auto b = vt->sample_2d_const(1u, make_float2(.5f), &mb);
      miss.write(0u, select(0u, 1u, (ma != vt_invalid_page) | (mb != vt_invalid_page)));
      dst.write(0u, make_float4(a.x, a.y, b.x, b.y));
    });
    std::uint32_t pending = 1u;
    luisa::float4 v{};
    for (unsigned pass = 0u; pending && pass < 5u; ++pass) {
      stream << sample(result, missing).dispatch(1u)
             << missing.copy_to(&pending) << result.copy_to(&v) << synchronize();
      if (pending) { vt->service_bitset_misses(stream); }
    }
    const auto eps = compressed ? .025f : .003f;
    std::cout << "Transfer views " << vt->stats().pool_summary << " samples="
              << v.x << "," << v.y << "," << v.z << "," << v.w << '\n';
    require(!pending && std::abs(v.x - .5f) < eps && std::abs(v.y - .21586f) < eps &&
                std::abs(v.z - .5f) < eps && std::abs(v.w - 128.f / 255.f) < eps,
            "texture transfer must precede interpolation without affecting a raw view");
  }
}

void test_filter_slots_mip(Device &device, Stream &stream) {
  using namespace compiler::svm;
  constexpr auto w = 128u, h = 64u;
  std::vector<float> pixels(w * h * 4u);
  for (auto i = 0u; i < w * h; ++i) {
    const auto x = i % w, y = i / w;
    pixels[i * 4u] = 0.75f * float(x & 1u) + 0.25f * float(((x >> 1u) ^ (y >> 2u)) & 1u);
    pixels[i * 4u + 1u] = 0.75f * float(y & 1u) + 0.25f * float(((y >> 1u) ^ (x >> 2u)) & 1u);
    pixels[i * 4u + 3u] = 1.0f;
  }
  const auto a = encode_exr_rgba32f(w, h, pixels);
  pixels[2] = 1.0f;
  const auto b = encode_exr_rgba32f(w, h, pixels);
  const auto info = probe_scene_image_info(a, "slots.exr");
  require(info.has_value(), "cannot probe EXR for slot test");
  const std::vector<VtProbedSceneImage> images{
      {.id = ImageId{1u}, .name = "slot_a.exr", .encoded_data = a,
       .alpha_type = ImageAlphaType::straight, .color_space = ImageColorSpace::data,
       .probed = *info},
      {.id = ImageId{2u}, .name = "slot_b.exr", .encoded_data = b,
       .alpha_type = ImageAlphaType::straight, .color_space = ImageColorSpace::data,
       .probed = *info}};
  const VirtualTextureCacheOptions options{
      .enabled = true, .gpu_cache_budget_bytes = 4ull << 20u, .physical_tile_size = 64u,
      .mip_mode = TextureMipMode::isotropic};
  // This first set also probes the off-diagonal positions used for Ptex.
  // The remaining sets straddle a tile edge, a four-page corner, the
  // second mip's tile edge and the image repeat boundary.
  constexpr auto steps = 256u * 32u;
  constexpr auto n = 5u * steps;
  std::vector<luisa::float2> uv(n);
  for (auto i = 0u; i < steps; ++i) {
    const auto t = (static_cast<float>(i / 32u) + 0.5f) / 256.0f +
                   (static_cast<float>(i % 32u) - 16.0f) * 0x1p-20f;
    uv[i] = luisa::make_float2((4.5f + t) / w, (3.5f + t) / h);
    uv[i + steps] = luisa::make_float2((59.5f + t) / w, (3.5f + t) / h);
    uv[i + 2u * steps] = luisa::make_float2((59.5f + t) / w, (60.5f - t) / h);
    uv[i + 3u * steps] = luisa::make_float2((119.0f + 2.f * t) / w, (30.5f - t) / h);
    uv[i + 4u * steps] = luisa::make_float2((127.5f + t) / w, (0.5f - t) / h);
  }
  auto coords = device.create_buffer<luisa::float2>(n);
  auto results = device.create_buffer<luisa::float4>(2u * n);
  auto misses = device.create_buffer<luisa::uint>(1u);
  auto heap = device.create_bindless_array(8u);
  stream << coords.copy_from(luisa::span{uv});
  for (const auto mode : {ImageInterpolation::linear, ImageInterpolation::cubic}) {
    std::vector<ImageBinding> handles;
    std::vector<ImageBindingGpu> bindings;
    for (auto i = 0u; i < 2u; ++i) {
      handles.push_back(ImageBinding{.resource_id = i + 1u, .interpolation = mode,
                                     .extension = ImageExtension::repeat});
      bindings.push_back(make_image_binding(i, mode, ImageExtension::repeat));
    }
    auto cache = VirtualTextureCache::create(device, stream, options, images, handles, bindings);
    require(cache != nullptr, "cannot allocate VT for slot test");
    auto sample = device.compile<1>(
        [&](BufferVar<luisa::float2> points, BufferVar<luisa::float4> values,
            BufferVar<luisa::uint> count, Int binding) noexcept {
          const auto i = dispatch_x();
          const auto pos = points.read(i % n);
          const Float width = ite(i < n, 0.f, 1.5f);
          const auto dx = make_float2(width / float(w), 0.f);
          const auto dy = make_float2(0.f, width / float(h));
          UInt miss = vt_invalid_page;
          VtLodSampleInfo lod;
          const auto ca = cache->sample_2d_const_mip(0, pos, dx, dy, &miss, true, &lod);
          const auto cb = cache->sample_2d_dynamic_mip(binding, pos, dx, dy, heap, &miss);
          $if(miss != vt_invalid_page) { count.atomic(0u).fetch_add(1u); };
          const auto correct_lod = ite(i < n, abs(lod.sampled_mip) <= 0.f,
                                      (lod.sampled_mip > 0.f) & (lod.sampled_mip < 1.f));
          values.write(i, ite(lod.valid & correct_lod, make_float4(ca.x, ca.y, cb.x, cb.y),
                              make_float4(-1.f)));
        });
    std::uint32_t pending = n;
    const std::uint32_t zero = 0u;
    for (auto round = 0u; pending && round < 4u; ++round) {
      stream << misses.copy_from(&zero)
             << sample(coords, results, misses, 1).dispatch(2u * n)
             << misses.copy_to(&pending) << synchronize();
      if (pending) { cache->service_bitset_misses(stream); }
    }
    require(!pending && cache->stats().tiles_loaded >= 12u, "two images must span pages in both levels");
    std::vector<luisa::float4> values(2u * n);
    stream << results.copy_to(luisa::span{values}) << synchronize();
    std::size_t changed = 0u;
    float peak = 0.f;
    std::array<float, 2u> low{1.f, 1.f}, high{};
    for (std::size_t i = 0u; i < values.size(); ++i) {
      const auto &v = values[i];
      low[i / n] = std::min(low[i / n], v.x);
      high[i / n] = std::max(high[i / n], v.x);
      const auto delta = std::max(std::abs(v.x - v.z), std::abs(v.y - v.w));
      require(std::isfinite(v.x) && std::isfinite(v.y) && std::isfinite(v.z) &&
                  std::isfinite(v.w) && v.x >= 0.f, "invalid filtered texel or LOD");
      changed += delta != 0.f;
      peak = std::max(peak, delta);
    }
    std::cout << "VT filtered slot changes=" << changed << " max=" << peak
              << " samples=" << values.size() << " cubic=" << (mode == ImageInterpolation::cubic)
              << " pages=" << cache->stats().tiles_loaded << '\n';
    require(high[0] > low[0] && high[1] > low[1], "both filter footprints must retain contrast");
    require(changed == 0u, "mipmapped VT depends on page placement or binding strategy");
  }
}

void test_linear_slot_invariance(Device &device, Stream &stream) {
  using namespace compiler::svm;
  constexpr std::uint32_t size = 128u;
  std::vector<float> pixels(size * size * 4u);
  for (std::uint32_t y = 0; y < size; ++y) {
    for (std::uint32_t x = 0; x < size; ++x) {
      const auto p = (y * size + x) * 4u;
      pixels[p] = static_cast<float>(x & 1u);
      pixels[p + 1u] = static_cast<float>(y & 1u);
      pixels[p + 3u] = 1.0f;
    }
  }
  const auto a = encode_exr_rgba32f(size, size, pixels);
  pixels[(size * (size / 2u) + 3u) * 4u + 2u] = 1.0f;
  const auto b = encode_exr_rgba32f(size, size, pixels);
  const auto info = probe_scene_image_info(a, "first.exr");
  require(info.has_value(), "Slot test failed to probe EXR");
  const std::vector<VtProbedSceneImage> images{
      {.id = ImageId{1u}, .name = "first.exr", .encoded_data = a,
       .alpha_type = ImageAlphaType::straight, .color_space = ImageColorSpace::data,
       .probed = *info},
      {.id = ImageId{2u}, .name = "second.exr", .encoded_data = b,
       .alpha_type = ImageAlphaType::straight, .color_space = ImageColorSpace::data,
       .probed = *info}};
  const std::vector<ImageBinding> handles{
      {.resource_id = 1u, .interpolation = ImageInterpolation::linear, .extension = ImageExtension::repeat},
      {.resource_id = 2u, .interpolation = ImageInterpolation::linear, .extension = ImageExtension::repeat}};
  std::vector<ImageBindingGpu> bindings;
  for (std::uint32_t i = 0; i < 2u; ++i) {
    bindings.push_back(make_image_binding(i, handles[i].interpolation, handles[i].extension));
  }
  VirtualTextureCacheOptions options{
      .enabled = true, .gpu_cache_budget_bytes = 4ull << 20u, .physical_tile_size = 64u};
  auto vt = VirtualTextureCache::create(device, stream, options, images, handles, bindings);
  // Independent reference: an ordinary unpaged copy of the first image.
  const auto decoded = decode_scene_image(a, "first.exr");
  require(decoded.has_value(), "Slot test failed to decode EXR");
  auto reference = device.create_image<float>(PixelStorage::FLOAT4, size, size);
  auto direct_heap = device.create_bindless_array(8u);
  direct_heap.emplace_on_update(0u, reference, Sampler::linear_point_repeat());
  stream << reference.copy_from(decoded->float_pixels.data()) << direct_heap.update();
  // Include exponent transitions caused by a border translation and
  // footprints on both sides of the logical page boundaries.
  constexpr std::array starts{0u, 4u, 8u, 12u, 14u, 28u, 30u, 54u, 56u, 62u, 110u, 126u};
  constexpr std::uint32_t n = 256u * 32u * starts.size();
  std::vector<luisa::float2> uv;
  uv.reserve(n);
  for (std::uint32_t i = 0; i < n; ++i) {
    const auto x = static_cast<float>(starts[i / (256u * 32u)]);
    const auto t = (static_cast<float>(i / 32u % 256u) + 0.5f) / 256.0f +
                   (static_cast<float>(i % 32u) - 16.0f) * 0x1p-20f;
    uv.push_back(luisa::make_float2((x + 0.5f + t) / size, (x + 0.5f + t) / size));
  }
  auto coords = device.create_buffer<luisa::float2>(n);
  auto results = device.create_buffer<luisa::float4>(2u * n);
  auto misses = device.create_buffer<luisa::uint>(1u);
  auto sample = device.compile<1>(
      [&](BufferVar<luisa::float2> uvs, BufferVar<luisa::float4> values,
          BufferVar<luisa::uint> count) noexcept {
        const auto i = dispatch_x();
        const auto pos = uvs.read(i);
        UInt ma = vt_invalid_page;
        UInt mb = vt_invalid_page;
        const auto ca = vt->sample_2d_const(0, pos, &ma);
        const auto cb = vt->sample_2d_const(1, pos, &mb);
        $if((ma != vt_invalid_page) | (mb != vt_invalid_page)) {
          count.atomic(0u).fetch_add(1u);
        };
        const auto actual = sample_texture_2d(
            direct_heap, 0u, pos, encode_image_sampling_family(handles[0].interpolation),
            encode_image_sampling_extension(handles[0].extension));
        values.write(i, make_float4(ca.x, ca.y, cb.x, cb.y));
        values.write(i + n, actual);
      });
  stream << coords.copy_from(luisa::span{uv});
  std::uint32_t pending = n;
  const std::uint32_t zero = 0u;
  for (unsigned attempt = 0; attempt < 4u && pending; ++attempt) {
    stream << misses.copy_from(&zero) << sample(coords, results, misses).dispatch(n)
           << misses.copy_to(&pending) << synchronize();
    if (pending) { vt->service_bitset_misses(stream); }
  }
  require(!pending && vt->stats().tiles_loaded >= 2u, "Slot test needs two resident pages");
  std::vector<luisa::float4> samples(2u * n);
  stream << results.copy_to(luisa::span{samples}) << synchronize();
  std::size_t changed = 0u, crossed = 0u;
  bool low = false, high = false;
  std::size_t disagree = 0u, flips = 0u;
  float peak = 0.f;
  for (std::size_t i = 0u; i < n; ++i) {
    const auto v = samples[i];
    const auto ref = samples[n + i];
    const auto diff = std::max(std::abs(v.x - ref.x), std::abs(v.y - ref.y));
    disagree += diff > 2.e-6f;
    flips += (v.x < 0.5f) != (ref.x < 0.5f) || (v.y < 0.5f) != (ref.y < 0.5f);
    peak = std::max(peak, diff);
    changed += v.x != v.z || v.y != v.w;
    crossed += (v.x < 0.5f) != (v.z < 0.5f) || (v.y < 0.5f) != (v.w < 0.5f);
    low |= v.x < 0.25f;
    high |= v.x > 0.75f;
  }
  std::cout << "VT slot changes=" << changed << " threshold crossings=" << crossed << '\n';
  std::cout << "VT direct mismatches=" << disagree << " threshold crossings=" << flips
            << " max=" << peak << " samples=" << n << '\n';
  require(low && high && changed == 0u, "Linear VT sampling depends on atlas placement");
  require(disagree == 0u && flips == 0u, "Linear VT weights differ from the direct sampler");
  test_filter_slots_mip(device, stream);
}

void test_byte4_and_float4_roundtrip(Device &device, Stream &stream) {
  std::cout << "[VT Test 1] BYTE4 0-ULP + FLOAT4 HDR parity...\n";
  constexpr std::uint32_t w = 131u;
  constexpr std::uint32_t h = 97u;

  std::vector<std::uint8_t> b4_pixels(static_cast<std::size_t>(w) * h * 4u);
  std::vector<float> f4_pixels(static_cast<std::size_t>(w) * h * 4u);
  for (std::uint32_t y = 0u; y < h; ++y) {
    for (std::uint32_t x = 0u; x < w; ++x) {
      const std::size_t idx = (static_cast<std::size_t>(y) * w + x) * 4u;
      const std::uint32_t linear_idx = y * w + x;
      // Cover every 0..255 value across R, G, B, A.
      b4_pixels[idx + 0u] = static_cast<std::uint8_t>(linear_idx & 0xffu);
      b4_pixels[idx + 1u] = static_cast<std::uint8_t>((linear_idx * 3u + 17u) & 0xffu);
      b4_pixels[idx + 2u] = static_cast<std::uint8_t>((linear_idx * 7u + 91u) & 0xffu);
      b4_pixels[idx + 3u] = static_cast<std::uint8_t>((linear_idx * 13u + 205u) & 0xffu);

      // Cover negative, zero, sub-unit, and >1 HDR floats.
      const float u = static_cast<float>(x) / static_cast<float>(w - 1u);
      const float v = static_cast<float>(y) / static_cast<float>(h - 1u);
      f4_pixels[idx + 0u] = -0.25f + 12.75f * u;
      f4_pixels[idx + 1u] = 12.5f * (1.0f - v) - 0.125f;
      f4_pixels[idx + 2u] = 0.0f + 6.25f * (u * v);
      f4_pixels[idx + 3u] = 0.5f + 0.5f * std::sin(u * 9.0f + v * 5.0f);
    }
  }

  const auto png_bytes = encode_png_rgba8(w, h, b4_pixels);
  const auto exr_bytes = encode_exr_rgba32f(w, h, f4_pixels);
  const auto b4_probe = probe_scene_image_info(png_bytes, "b4.png");
  const auto f4_probe = probe_scene_image_info(exr_bytes, "f4.exr");
  require(b4_probe.has_value() && b4_probe->width == w && b4_probe->height == h &&
              b4_probe->storage == io::DecodedImageStorage::unorm8,
          "PNG probe mismatch");
  require(f4_probe.has_value() && f4_probe->width == w && f4_probe->height == h &&
              f4_probe->storage == io::DecodedImageStorage::float32,
          "EXR probe mismatch");

  const std::vector<VtProbedSceneImage> probed_images{
      VtProbedSceneImage{.id = ImageId{1u},
                         .name = "b4.png",
                         .encoded_data = png_bytes,
                         .alpha_type = ImageAlphaType::straight,
                         .color_space = ImageColorSpace::data,
                         .load_failed = false,
                         .force_direct = false,
                         .probed = *b4_probe},
      VtProbedSceneImage{.id = ImageId{2u},
                         .name = "f4.exr",
                         .encoded_data = exr_bytes,
                         .alpha_type = ImageAlphaType::straight,
                         .color_space = ImageColorSpace::data,
                         .load_failed = false,
                         .force_direct = false,
                         .probed = *f4_probe}};

  auto decoded_b4 = decode_scene_image(png_bytes, "b4.png");
  auto decoded_f4 = decode_scene_image(exr_bytes, "f4.exr");
  require(decoded_b4.has_value() && decoded_b4->storage == io::DecodedImageStorage::unorm8,
          "decoded PNG mismatch");
  require(decoded_f4.has_value() && decoded_f4->storage == io::DecodedImageStorage::float32,
          "decoded EXR mismatch");

  auto tex_b4 = device.create_image<float>(PixelStorage::BYTE4, w, h);
  auto tex_f4 = device.create_image<float>(PixelStorage::FLOAT4, w, h);
  BindlessArray direct_heap = device.create_bindless_array(8u);
  direct_heap.emplace_on_update(0u, tex_b4, Sampler::point_repeat());
  direct_heap.emplace_on_update(1u, tex_b4, Sampler::linear_point_repeat());
  direct_heap.emplace_on_update(2u, tex_b4, Sampler::linear_point_repeat());
  direct_heap.emplace_on_update(3u, tex_f4, Sampler::point_repeat());
  direct_heap.emplace_on_update(4u, tex_f4, Sampler::linear_point_repeat());
  direct_heap.emplace_on_update(5u, tex_f4, Sampler::linear_point_repeat());
  stream << tex_b4.copy_from(decoded_b4->unorm8_pixels.data())
         << tex_f4.copy_from(decoded_f4->float_pixels.data())
         << direct_heap.update() << synchronize();

  using compiler::svm::ImageBinding;
  using compiler::svm::ImageExtension;
  using compiler::svm::ImageInterpolation;
  const std::vector<ImageBinding> handles{
      {.resource_id = 1u, .interpolation = ImageInterpolation::closest, .extension = ImageExtension::repeat},
      {.resource_id = 1u, .interpolation = ImageInterpolation::linear, .extension = ImageExtension::repeat},
      {.resource_id = 1u, .interpolation = ImageInterpolation::cubic, .extension = ImageExtension::repeat},
      {.resource_id = 2u, .interpolation = ImageInterpolation::closest, .extension = ImageExtension::repeat},
      {.resource_id = 2u, .interpolation = ImageInterpolation::linear, .extension = ImageExtension::repeat},
      {.resource_id = 2u, .interpolation = ImageInterpolation::cubic, .extension = ImageExtension::repeat}};
  std::vector<ImageBindingGpu> gpu_bindings;
  for (std::uint32_t i = 0u; i < handles.size(); ++i) {
    gpu_bindings.push_back(make_image_binding(
        i, handles[i].interpolation, handles[i].extension));
  }

  VirtualTextureCacheOptions vt_opts{
      .enabled = true,
      .gpu_cache_budget_bytes = 64ull * 1024ull * 1024ull,
      .physical_tile_size = 64u};
  auto vt = VirtualTextureCache::create(device, stream, vt_opts, probed_images,
                                        handles, gpu_bindings);

  std::vector<luisa::float2> test_uvs;
  test_uvs.reserve(static_cast<std::size_t>(w) * h * 2u);
  for (std::uint32_t y = 0u; y < h; ++y) {
    for (std::uint32_t x = 0u; x < w; ++x) {
      test_uvs.push_back(luisa::make_float2((static_cast<float>(x) + 0.5f) / w,
                                            (static_cast<float>(y) + 0.5f) / h));
    }
  }
  for (std::uint32_t y = 0u; y < h; ++y) {
    for (std::uint32_t x = 0u; x < w; ++x) {
      test_uvs.push_back(luisa::make_float2((static_cast<float>(x) + 0.37f) / w,
                                            (static_cast<float>(y) + 0.61f) / h));
    }
  }

  const auto n = static_cast<std::uint32_t>(test_uvs.size());
  auto uv_buf = device.create_buffer<luisa::float2>(n);
  auto vt_out = device.create_buffer<luisa::float4>(n * 6u);
  auto direct_out = device.create_buffer<luisa::float4>(n * 6u);
  auto miss_count = device.create_buffer<luisa::uint>(1u);
  stream << uv_buf.copy_from(luisa::span{test_uvs}) << synchronize();

  auto test_shader = device.compile<1>(
      [&](BufferVar<luisa::float2> uvs, BufferVar<luisa::float4> vt_res,
          BufferVar<luisa::float4> dir_res, BufferVar<luisa::uint> misses,
          UInt count) noexcept {
        const auto i = dispatch_x();
        $if(i >= count) { $return(); };
        const auto uv = uvs.read(i);
        for (std::uint32_t b = 0u; b < 6u; ++b) {
          UInt miss = vt_invalid_page;
          const auto vt_val = vt->sample_2d_const(static_cast<std::int32_t>(b), uv, &miss);
          $if(miss != vt_invalid_page) { misses.atomic(0u).fetch_add(1u); };
          const auto interp = encode_image_sampling_family(handles[b].interpolation);
          const auto ext = encode_image_sampling_extension(handles[b].extension);
          const auto dir_val = sample_texture_2d(direct_heap, b, uv, interp, ext);
          vt_res.write(b * count + i, vt_val);
          dir_res.write(b * count + i, dir_val);
        }
      });

  std::uint32_t zero_u32 = 0u;
  std::uint32_t host_misses = 0u;
  bool clean = false;
  for (int iter = 0; iter < 8; ++iter) {
    stream << miss_count.copy_from(&zero_u32)
           << test_shader(uv_buf, vt_out, direct_out, miss_count, n).dispatch(n)
           << miss_count.copy_to(&host_misses) << synchronize();
    if (host_misses == 0u) {
      clean = true;
      break;
    }
    vt->service_bitset_misses(stream);
  }
  require(clean, "Test 1 did not reach 0 misses after servicing");

  std::vector<luisa::float4> host_vt(n * 6u);
  std::vector<luisa::float4> host_dir(n * 6u);
  stream << vt_out.copy_to(luisa::span{host_vt})
         << direct_out.copy_to(luisa::span{host_dir}) << synchronize();

  const std::size_t texel_count = static_cast<std::size_t>(w) * h;
  for (std::uint32_t b = 0u; b < 6u; ++b) {
    const bool is_b4 = (b < 3u);
    const bool is_closest = (b == 0u || b == 3u);
    double max_err = 0.0;
    const std::size_t begin_i = is_closest ? 0u : texel_count;
    const std::size_t end_i = is_closest ? texel_count : n;
    for (std::size_t i = begin_i; i < end_i; ++i) {
      const auto a = host_vt[static_cast<std::size_t>(b) * n + i];
      const auto d = host_dir[static_cast<std::size_t>(b) * n + i];
      for (int c = 0; c < 4; ++c) {
        const float av = (&a.x)[c];
        const float dv = (&d.x)[c];
        require(std::isfinite(av), "non-finite VT value in Test 1");
        const double diff = std::abs(static_cast<double>(av) - static_cast<double>(dv));
        max_err = std::max(max_err, diff);
        if (is_closest) {
          require(av == dv,
                  "Test 1 Closest mismatch (> 0 ULP): binding=" +
                      std::to_string(b));
        } else if (is_b4) {
          // GPU hardware BYTE4 samplers quantize sub-texel lerp weights to ~8 bits.
          require(diff <= 0.006,
                  "Test 1 BYTE4 filtered mismatch: diff=" + std::to_string(diff));
        } else {
          const double tol = 2e-4 + 1e-4 * std::max(std::abs(av), std::abs(dv));
          require(diff <= tol,
                  "Test 1 FLOAT4 filtered mismatch: diff=" + std::to_string(diff));
        }
      }
    }
    std::cout << "  binding " << b << " max_abs_diff=" << max_err << '\n';
  }
}

void test_npot_wrap_filter_matrix(Device &device, Stream &stream) {
  std::cout << "[VT Test 2] NPOT 127x73 4x3 wrap x filter const & dynamic parity...\n";
  constexpr std::uint32_t w = 127u;
  constexpr std::uint32_t h = 73u;

  std::vector<std::uint8_t> rgba8(static_cast<std::size_t>(w) * h * 4u);
  for (std::uint32_t y = 0u; y < h; ++y) {
    for (std::uint32_t x = 0u; x < w; ++x) {
      const std::size_t idx = (static_cast<std::size_t>(y) * w + x) * 4u;
      rgba8[idx + 0u] = static_cast<std::uint8_t>((x * 29u + y * 7u + 13u) & 0xffu);
      rgba8[idx + 1u] = static_cast<std::uint8_t>((x * 11u + y * 53u + 41u) & 0xffu);
      rgba8[idx + 2u] = static_cast<std::uint8_t>((x * 43u + y * 19u + 79u) & 0xffu);
      rgba8[idx + 3u] = static_cast<std::uint8_t>((x * 5u + y * 37u + 128u) & 0xffu);
    }
  }
  const auto png_bytes = encode_png_rgba8(w, h, rgba8);
  const auto probed = probe_scene_image_info(png_bytes, "npot.png");
  require(probed.has_value() && probed->width == w && probed->height == h,
          "Test 2 PNG probe failed");
  const auto decoded = decode_scene_image(png_bytes, "npot.png");
  require(decoded.has_value(), "Test 2 PNG decode failed");

  auto direct_tex = device.create_image<float>(PixelStorage::BYTE4, w, h);
  BindlessArray direct_heap = device.create_bindless_array(16u);

  using compiler::svm::ImageBinding;
  using compiler::svm::ImageExtension;
  using compiler::svm::ImageInterpolation;
  constexpr std::array exts{ImageExtension::repeat, ImageExtension::clip,
                            ImageExtension::extend, ImageExtension::mirror};
  constexpr std::array interps{ImageInterpolation::closest,
                               ImageInterpolation::linear,
                               ImageInterpolation::cubic};

  std::vector<ImageBinding> handles;
  std::vector<ImageBindingGpu> gpu_bindings;
  for (std::uint32_t ei = 0u; ei < exts.size(); ++ei) {
    for (std::uint32_t ii = 0u; ii < interps.size(); ++ii) {
      const auto b_idx = static_cast<std::uint32_t>(handles.size());
      handles.push_back(ImageBinding{.resource_id = 10u,
                                     .interpolation = interps[ii],
                                     .extension = exts[ei]});
      gpu_bindings.push_back(
          make_image_binding(b_idx, interps[ii], exts[ei]));
      direct_heap.emplace_on_update(
          b_idx, direct_tex, texture_sampler(interps[ii], exts[ei]));
    }
  }
  stream << direct_tex.copy_from(decoded->unorm8_pixels.data())
         << direct_heap.update() << synchronize();

  const std::vector<VtProbedSceneImage> probed_images{
      VtProbedSceneImage{.id = ImageId{10u},
                         .name = "npot.png",
                         .encoded_data = png_bytes,
                         .alpha_type = ImageAlphaType::straight,
                         .color_space = ImageColorSpace::data,
                         .probed = *probed}};

  // Build test points: corners, tile seam texels (60 for P=64; 124 for P=128), interior, and out-of-range UVs.
  const std::array<float, 18> coord_x_texels{
      -1.75f * w, -0.01f * w, 0.0f,   0.5f,   1.5f,   59.5f,
      60.2f,      60.5f,      61.5f,  120.5f, 123.5f, 124.2f,
      124.5f,     125.5f,     126.5f, 1.0f * w, 1.01f * w, 2.37f * w};
  const std::array<float, 12> coord_y_texels{
      -1.75f * h, -0.01f * h, 0.0f, 0.5f, 59.5f, 60.3f,
      61.5f,      72.5f,      1.0f * h, 1.01f * h, 2.37f * h, 36.25f};

  std::vector<luisa::float2> center_uvs;
  std::vector<luisa::float2> general_uvs;
  for (std::uint32_t y : {0u, 1u, 59u, 60u, 61u, 72u}) {
    for (std::uint32_t x : {0u, 1u, 59u, 60u, 61u, 119u, 120u, 123u, 124u, 125u, 126u}) {
      center_uvs.push_back(luisa::make_float2((static_cast<float>(x) + 0.5f) / w,
                                              (static_cast<float>(y) + 0.5f) / h));
    }
  }
  for (const float tx : coord_x_texels) {
    for (const float ty : coord_y_texels) {
      general_uvs.push_back(luisa::make_float2(tx / static_cast<float>(w),
                                               ty / static_cast<float>(h)));
    }
  }
  // Exact boundary normalized UVs requested in spec.
  for (const float u : {-1.75f, -0.01f, 0.0f, 0.5f, 1.0f, 1.01f, 2.37f}) {
    for (const float v : {-1.75f, -0.01f, 0.0f, 0.5f, 1.0f, 1.01f, 2.37f}) {
      general_uvs.push_back(luisa::make_float2(u, v));
    }
  }

  std::vector<luisa::float2> all_uvs = center_uvs;
  all_uvs.insert(all_uvs.end(), general_uvs.begin(), general_uvs.end());
  const std::size_t center_count = center_uvs.size();
  const std::uint32_t u_count = static_cast<std::uint32_t>(all_uvs.size());
  const std::uint32_t b_count = static_cast<std::uint32_t>(handles.size());
  const std::uint32_t total = u_count * b_count;

  auto uv_buf = device.create_buffer<luisa::float2>(u_count);
  auto const_out = device.create_buffer<luisa::float4>(total);
  auto dyn_out = device.create_buffer<luisa::float4>(total);
  auto ref_out = device.create_buffer<luisa::float4>(total);
  auto miss_count = device.create_buffer<luisa::uint>(1u);
  stream << uv_buf.copy_from(luisa::span{all_uvs}) << synchronize();

  const TempDirGuard disk_guard{"psycles_vt_npot_disk_test"};

  struct MatrixRunResult {
    VirtualTextureCacheStats stats{};
    std::vector<luisa::float4> h_c;
    std::vector<luisa::float4> h_d;
  };

  auto run_vt_matrix_case = [&](std::string_view tag,
                                const VirtualTextureCacheOptions &vt_opts,
                                const std::vector<luisa::float4> *expected_c,
                                const std::vector<luisa::float4> *expected_d) {
    auto vt = VirtualTextureCache::create(device, stream, vt_opts, probed_images,
                                          handles, gpu_bindings);
    auto eval_kernel = device.compile<1>(
        [&](BufferVar<luisa::float2> uvs, BufferVar<luisa::float4> out_c,
            BufferVar<luisa::float4> out_d, BufferVar<luisa::float4> out_ref,
            BufferVar<luisa::uint> misses, UInt n_uv) noexcept {
          const auto u_idx = dispatch_x();
          $if(u_idx >= n_uv) { $return(); };
          const auto uv = uvs.read(u_idx);
          for (std::uint32_t b = 0u; b < 12u; ++b) {
            UInt miss_c = vt_invalid_page;
            UInt miss_d = vt_invalid_page;
            const auto vc =
                vt->sample_2d_const(static_cast<std::int32_t>(b), uv, &miss_c);
            const auto vd = vt->sample_2d_dynamic(
                Int(static_cast<std::int32_t>(b)), uv, direct_heap, &miss_d);
            $if((miss_c != vt_invalid_page) | (miss_d != vt_invalid_page)) {
              misses.atomic(0u).fetch_add(1u);
            };
            const auto interp =
                encode_image_sampling_family(handles[b].interpolation);
            const auto ext =
                encode_image_sampling_extension(handles[b].extension);
            const auto vr =
                sample_texture_2d(direct_heap, b, uv, interp, ext);
            const auto out_idx = b * n_uv + u_idx;
            out_c.write(out_idx, vc);
            out_d.write(out_idx, vd);
            out_ref.write(out_idx, vr);
          }
        });

    std::uint32_t zero_u32 = 0u;
    std::uint32_t host_misses = 0u;
    bool clean = false;
    for (int iter = 0; iter < 8; ++iter) {
      stream << miss_count.copy_from(&zero_u32)
             << eval_kernel(uv_buf, const_out, dyn_out, ref_out, miss_count,
                            u_count)
                    .dispatch(u_count)
             << miss_count.copy_to(&host_misses) << synchronize();
      if (host_misses == 0u) {
        clean = true;
        break;
      }
      vt->service_bitset_misses(stream);
    }
    require(clean, "Test 2 did not converge to 0 misses: " + std::string{tag});

    MatrixRunResult out;
    out.stats = vt->stats();
    out.h_c.resize(total);
    out.h_d.resize(total);
    std::vector<luisa::float4> h_r(total);
    stream << const_out.copy_to(luisa::span{out.h_c})
           << dyn_out.copy_to(luisa::span{out.h_d})
           << ref_out.copy_to(luisa::span{h_r}) << synchronize();

    for (std::uint32_t b = 0u; b < b_count; ++b) {
      const bool is_closest =
          (handles[b].interpolation == ImageInterpolation::closest);
      for (std::uint32_t u = 0u; u < u_count; ++u) {
        const std::size_t idx = static_cast<std::size_t>(b) * u_count + u;
        for (int c = 0; c < 4; ++c) {
          const float vc = (&out.h_c[idx].x)[c];
          const float vd = (&out.h_d[idx].x)[c];
          const float vr = (&h_r[idx].x)[c];
          require(std::isfinite(vc) && std::isfinite(vd),
                  "non-finite Test 2 sample");
          require(std::abs(vc - vd) <= 1e-4f,
                  "Test 2 const vs dynamic mismatch at binding=" +
                      std::to_string(b) + " u=" + std::to_string(u));
          const double diff =
              std::abs(static_cast<double>(vc) - static_cast<double>(vr));
          if (is_closest) {
            if (u < center_count) {
              require(vc == vr, "Test 2 Closest seam/center mismatch (> 0 ULP)");
            } else if (all_uvs[u].x != 0.0f && all_uvs[u].x != 1.0f &&
                       all_uvs[u].y != 0.0f && all_uvs[u].y != 1.0f) {
              require(vc == vr,
                      "Test 2 Closest non-integer-edge mismatch: got=" +
                          std::to_string(vc) + " ref=" + std::to_string(vr));
            }
          } else {
            require(diff <= 0.008, "Test 2 filtered mismatch at binding=" +
                                       std::to_string(b) +
                                       " u=" + std::to_string(u) +
                                       " diff=" + std::to_string(diff));
          }
        }
      }
    }
    if (expected_c != nullptr) {
      require(out.h_c.size() == expected_c->size() &&
                  std::memcmp(out.h_c.data(), expected_c->data(),
                              out.h_c.size() * sizeof(luisa::float4)) == 0,
              "Test 2 prepack GPU parity mismatch (const): " +
                  std::string{tag});
    }
    if (expected_d != nullptr) {
      require(out.h_d.size() == expected_d->size() &&
                  std::memcmp(out.h_d.data(), expected_d->data(),
                              out.h_d.size() * sizeof(luisa::float4)) == 0,
              "Test 2 prepack GPU parity mismatch (dynamic): " +
                  std::string{tag});
    }
    return out;
  };

  for (const std::uint32_t tile_size : {64u, 128u}) {
    const std::string ptag = "P=" + std::to_string(tile_size);
    VirtualTextureCacheOptions off_opts{
        .enabled = true,
        .gpu_cache_budget_bytes = 64ull * 1024ull * 1024ull,
        .physical_tile_size = tile_size,
        .prepack_mode = VirtualTexturePrepackMode::off};
    const auto off_res =
        run_vt_matrix_case(ptag + "_off", off_opts, nullptr, nullptr);

    VirtualTextureCacheOptions mem_warm_opts = off_opts;
    mem_warm_opts.prepack_mode = VirtualTexturePrepackMode::memory;
    mem_warm_opts.host_prepacked_cache_budget_bytes = 64ull * 1024ull * 1024ull;
    mem_warm_opts.prepack_warm_on_init = true;
    const auto mem_warm_res = run_vt_matrix_case(
        ptag + "_mem_warm", mem_warm_opts, &off_res.h_c, &off_res.h_d);
    require(mem_warm_res.stats.prepack_hits > 0u &&
                mem_warm_res.stats.prepack_misses == 0u,
            "Test 2 " + ptag + " mem_warm expected hits>0 and misses==0");

    VirtualTextureCacheOptions mem_lazy_opts = mem_warm_opts;
    mem_lazy_opts.prepack_warm_on_init = false;
    const auto mem_lazy_res = run_vt_matrix_case(
        ptag + "_mem_lazy", mem_lazy_opts, &off_res.h_c, &off_res.h_d);
    require(mem_lazy_res.stats.prepack_misses > 0u,
            "Test 2 " + ptag + " mem_lazy expected misses>0");

    VirtualTextureCacheOptions disk_opts = mem_lazy_opts;
    disk_opts.prepack_mode = VirtualTexturePrepackMode::disk;
    disk_opts.prepack_disk_dir = disk_guard.dir.string();
    const auto disk_cold_res = run_vt_matrix_case(
        ptag + "_disk_cold", disk_opts, &off_res.h_c, &off_res.h_d);
    require(disk_cold_res.stats.prepack_disk_writes > 0u,
            "Test 2 " + ptag + " disk_cold expected disk_writes>0");

    const auto disk_warm_res = run_vt_matrix_case(
        ptag + "_disk_warm", disk_opts, &off_res.h_c, &off_res.h_d);
    require(disk_warm_res.stats.images_decoded == 0u &&
                disk_warm_res.stats.prepack_disk_reads > 0u,
            "Test 2 " + ptag +
                " disk_warm expected images_decoded==0 and disk_reads>0");

    if (supports_dstorage_upload(device)) {
      VirtualTextureCacheOptions ds_staging = disk_opts;
      ds_staging.host_prepacked_cache_budget_bytes = 0ull;
      ds_staging.dstorage_mode = VirtualTextureDStorageMode::staging;
      const auto ds_st_res = run_vt_matrix_case(
          ptag + "_dstorage_staging", ds_staging, &off_res.h_c, &off_res.h_d);
      require(ds_st_res.stats.active_dstorage_mode ==
                      VirtualTextureDStorageMode::staging &&
                  ds_st_res.stats.images_decoded == 0u &&
                  ds_st_res.stats.dstorage_staging_reads > 0u &&
                  ds_st_res.stats.dstorage_staging_bytes > 0u,
              "Test 2 " + ptag + " dstorage staging assertions failed");

      VirtualTextureCacheOptions ds_bypass = ds_staging;
      ds_bypass.dstorage_bypass_os_cache = true;
      const auto ds_bp_res = run_vt_matrix_case(
          ptag + "_dstorage_staging_bypass", ds_bypass, &off_res.h_c,
          &off_res.h_d);
      require(ds_bp_res.stats.images_decoded == 0u &&
                  ds_bp_res.stats.dstorage_staging_reads > 0u,
              "Test 2 " + ptag + " dstorage bypass_os_cache assertions failed");

      VirtualTextureCacheOptions ds_direct = ds_staging;
      ds_direct.dstorage_mode = VirtualTextureDStorageMode::direct_atlas;
      const auto ds_dir_res = run_vt_matrix_case(
          ptag + "_dstorage_direct_atlas", ds_direct, &off_res.h_c,
          &off_res.h_d);
      require(ds_dir_res.stats.active_dstorage_mode ==
                      VirtualTextureDStorageMode::direct_atlas &&
                  ds_dir_res.stats.images_decoded == 0u &&
                  ds_dir_res.stats.dstorage_direct_reads > 0u &&
                  ds_dir_res.stats.dstorage_direct_bytes > 0u,
              "Test 2 " + ptag + " dstorage direct_atlas assertions failed");

      VirtualTextureCacheOptions ds_auto = ds_staging;
      ds_auto.dstorage_mode = VirtualTextureDStorageMode::auto_select;
      const auto ds_auto_res = run_vt_matrix_case(
          ptag + "_dstorage_auto", ds_auto, &off_res.h_c, &off_res.h_d);
      require(ds_auto_res.stats.active_dstorage_mode !=
                      VirtualTextureDStorageMode::off &&
                  ds_auto_res.stats.images_decoded == 0u &&
                  (ds_auto_res.stats.dstorage_staging_reads +
                   ds_auto_res.stats.dstorage_direct_reads) > 0u,
              "Test 2 " + ptag + " dstorage auto assertions failed");

      VirtualTextureCacheOptions ds_fallback = off_opts;
      ds_fallback.dstorage_mode = VirtualTextureDStorageMode::staging;
      const auto ds_fb_res = run_vt_matrix_case(
          ptag + "_dstorage_prepack_off_fallback", ds_fallback, &off_res.h_c,
          &off_res.h_d);
      require(ds_fb_res.stats.active_dstorage_mode ==
                  VirtualTextureDStorageMode::off,
              "Test 2 " + ptag +
                  " dstorage without prepack=disk must fall back to off");
    }
  }
  std::cout << "  all 12 wrap x filter combos passed across P=64/128 x prepack={off,mem_warm,mem_lazy,disk_cold,disk_warm,dstorage}!\n";
}

void test_lazy_decode_proof(Device &device) {
  std::cout << "[VT Test 3] Lazy decode proof (2 PNGs, 1 visible)...\n";
  auto make_png = [](std::uint8_t base_r, std::uint8_t base_g) {
    constexpr std::uint32_t s = 64u;
    std::vector<std::uint8_t> px(static_cast<std::size_t>(s) * s * 4u);
    for (std::uint32_t y = 0u; y < s; ++y) {
      for (std::uint32_t x = 0u; x < s; ++x) {
        const std::size_t i = (static_cast<std::size_t>(y) * s + x) * 4u;
        px[i + 0u] = static_cast<std::uint8_t>((base_r + x * 2u) & 0xffu);
        px[i + 1u] = static_cast<std::uint8_t>((base_g + y * 3u) & 0xffu);
        px[i + 2u] = 96u;
        px[i + 3u] = 255u;
      }
    }
    return encode_png_rgba8(s, s, px);
  };

  SceneSnapshot scene;
  scene.images.emplace(ImageId{1u}, ImageDesc{.name = "visible.png",
                                              .color_space = ImageColorSpace::data,
                                              .alpha_type = ImageAlphaType::straight,
                                              .width = 64u,
                                              .height = 64u,
                                              .encoded_data = make_png(20u, 40u)});
  scene.images.emplace(ImageId{2u}, ImageDesc{.name = "occluded.png",
                                              .color_space = ImageColorSpace::data,
                                              .alpha_type = ImageAlphaType::straight,
                                              .width = 64u,
                                              .height = 64u,
                                              .encoded_data = make_png(180u, 10u)});
  scene.materials.emplace(
      MaterialId{1u}, MaterialDesc{.name = "VisibleMat",
                                   .shader = make_textured_emission_shader(ImageId{1u})});
  scene.materials.emplace(
      MaterialId{2u}, MaterialDesc{.name = "OccludedMat",
                                   .shader = make_textured_emission_shader(ImageId{2u})});
  scene.geometries.emplace(
      GeometryId{1u}, make_quad_mesh(-5.0f, 5.0f, -5.0f, 5.0f, 0.0f, MaterialId{1u}));
  scene.geometries.emplace(
      GeometryId{2u}, make_quad_mesh(-2.0f, 2.0f, -2.0f, 2.0f, -4.0f, MaterialId{2u}));
  scene.instances.emplace(InstanceId{1u}, InstanceDesc{.name = "Front", .geometry = GeometryId{1u}});
  scene.instances.emplace(InstanceId{2u}, InstanceDesc{.name = "Back", .geometry = GeometryId{2u}});
  scene.cameras.emplace(CameraId{1u},
                        CameraDesc{.name = "Cam",
                                   .projection = CameraProjection::orthographic,
                                   .transform = translated(0.0f, 0.0f, 3.0f),
                                   .orthographic_scale = 2.0f});
  scene.active_camera = CameraId{1u};
  scene.world_sampling = WorldSampling::none;

  const auto baseline = render_test_scene(
      device, scene, PathScheduler::wavefront_staged, {.enabled = false},
      16u, 16u, 2u);

  for (const auto sched :
       {PathScheduler::wavefront, PathScheduler::wavefront_staged}) {
    VirtualTextureCacheStats stats{};
    const auto vt_sink = render_test_scene(
        device, scene, sched,
        {.enabled = true, .gpu_cache_budget_bytes = 64ull * 1024ull * 1024ull},
        16u, 16u, 2u, &stats);
    const auto diff = compare_combined_pass(vt_sink, baseline);
    require(stats.virtual_images == 2u, "expected 2 virtual images");
    require(stats.images_decoded == 1u,
            "lazy decode failed: expected 1 decoded image, got " +
                std::to_string(stats.images_decoded));
    require(diff.invalid_pixels == 0u && diff.max_abs <= 0.01,
            "Test 3 pixel parity failed: max_abs=" + std::to_string(diff.max_abs));
    std::cout << "  scheduler=" << static_cast<int>(sched)
              << " decoded=" << stats.images_decoded << "/2 max_abs=" << diff.max_abs
              << '\n';
  }
}

void test_tiny_budget_eviction_stress(Device &device) {
  std::cout << "[VT Test 4] 256 KiB tiny-budget eviction stress...\n";
  constexpr std::uint32_t s = 512u;
  std::vector<std::uint8_t> px(static_cast<std::size_t>(s) * s * 4u);
  for (std::uint32_t y = 0u; y < s; ++y) {
    for (std::uint32_t x = 0u; x < s; ++x) {
      const std::size_t i = (static_cast<std::size_t>(y) * s + x) * 4u;
      const auto tx = x / 60u;
      const auto ty = y / 60u;
      px[i + 0u] = static_cast<std::uint8_t>((tx * 29u + x) & 0xffu);
      px[i + 1u] = static_cast<std::uint8_t>((ty * 31u + y) & 0xffu);
      px[i + 2u] = static_cast<std::uint8_t>(((tx + ty) * 19u + 40u) & 0xffu);
      px[i + 3u] = 255u;
    }
  }
  const auto png_bytes = encode_png_rgba8(s, s, px);

  SceneSnapshot scene;
  scene.images.emplace(ImageId{1u}, ImageDesc{.name = "big.png",
                                              .color_space = ImageColorSpace::data,
                                              .alpha_type = ImageAlphaType::straight,
                                              .width = s,
                                              .height = s,
                                              .encoded_data = png_bytes});
  scene.materials.emplace(
      MaterialId{1u}, MaterialDesc{.name = "BigMat",
                                   .shader = make_textured_emission_shader(ImageId{1u})});
  scene.geometries.emplace(
      GeometryId{1u}, make_quad_mesh(-1.0f, 1.0f, -1.0f, 1.0f, 0.0f, MaterialId{1u}));
  scene.instances.emplace(InstanceId{1u}, InstanceDesc{.name = "Quad", .geometry = GeometryId{1u}});
  scene.cameras.emplace(CameraId{1u},
                        CameraDesc{.name = "Cam",
                                   .projection = CameraProjection::orthographic,
                                   .transform = translated(0.0f, 0.0f, 3.0f),
                                   .orthographic_scale = 2.0f});
  scene.active_camera = CameraId{1u};
  scene.world_sampling = WorldSampling::none;

  const auto baseline = render_test_scene(
      device, scene, PathScheduler::wavefront_staged, {.enabled = false},
      32u, 32u, 8u);

  for (const auto sched :
       {PathScheduler::wavefront, PathScheduler::wavefront_staged}) {
    VirtualTextureCacheStats stats{};
    const auto vt_sink = render_test_scene(
        device, scene, sched,
        {.enabled = true,
         .gpu_cache_budget_bytes = 256ull * 1024ull,
         .physical_tile_size = 64u},
        32u, 32u, 8u, &stats);
    const auto diff = compare_combined_pass(vt_sink, baseline);
    std::cout << "  scheduler=" << static_cast<int>(sched)
              << " pages=" << stats.byte4_virtual_pages
              << " cap=" << stats.byte4_cache_capacity
              << " peak=" << stats.byte4_peak_resident
              << " batches=" << stats.fault_batches
              << " loaded=" << stats.tiles_loaded
              << " evicted=" << stats.tiles_evicted
              << " max_abs=" << diff.max_abs << '\n';
    require(stats.byte4_virtual_pages == 81u, "expected 81 virtual pages for 512x512 at T=60");
    require(stats.byte4_cache_capacity == 16u, "expected 16-tile capacity for 256 KiB budget");
    require(stats.byte4_peak_resident <= stats.byte4_cache_capacity,
            "resident tiles exceeded bounded budget");
    require(stats.tiles_evicted > 0u, "expected evictions under 256 KiB budget");
    require(stats.fault_batches >= 2u, "expected >= 2 fault batches under eviction");
    require(diff.invalid_pixels == 0u && diff.max_abs <= 0.02,
            "Test 4 pixel parity failed: max_abs=" + std::to_string(diff.max_abs));
  }
}

void test_multistage_parity(Device &device) {
  std::cout << "[VT Test 5] Multi-stage parity (surface, shadow, area light, world env)...\n";
  auto make_checker_png = [](std::uint32_t w, std::uint32_t h,
                             std::array<std::uint8_t, 4> c0,
                             std::array<std::uint8_t, 4> c1) {
    std::vector<std::uint8_t> px(static_cast<std::size_t>(w) * h * 4u);
    for (std::uint32_t y = 0u; y < h; ++y) {
      for (std::uint32_t x = 0u; x < w; ++x) {
        const bool alt = ((x / 16u + y / 16u) & 1u) != 0u;
        const auto &c = alt ? c1 : c0;
        const std::size_t i = (static_cast<std::size_t>(y) * w + x) * 4u;
        px[i + 0u] = c[0u];
        px[i + 1u] = c[1u];
        px[i + 2u] = c[2u];
        px[i + 3u] = c[3u];
      }
    }
    return encode_png_rgba8(w, h, px);
  };

  constexpr std::uint32_t env_w = 128u;
  constexpr std::uint32_t env_h = 64u;
  std::vector<float> env_px(static_cast<std::size_t>(env_w) * env_h * 4u);
  for (std::uint32_t y = 0u; y < env_h; ++y) {
    for (std::uint32_t x = 0u; x < env_w; ++x) {
      const float u = static_cast<float>(x) / static_cast<float>(env_w);
      const float v = static_cast<float>(y) / static_cast<float>(env_h);
      const std::size_t i = (static_cast<std::size_t>(y) * env_w + x) * 4u;
      env_px[i + 0u] = 0.25f + 0.45f * u;
      env_px[i + 1u] = 0.30f + 0.35f * (1.0f - v);
      env_px[i + 2u] = 0.55f + 0.25f * std::sin(u * 6.28318f);
      env_px[i + 3u] = 1.0f;
    }
  }

  SceneSnapshot scene;
  // Image 1 & 2: two surface textures.
  scene.images.emplace(
      ImageId{1u},
      ImageDesc{.name = "surf_a.png",
                .color_space = ImageColorSpace::data,
                .alpha_type = ImageAlphaType::straight,
                .width = 128u,
                .height = 128u,
                .encoded_data = make_checker_png(128u, 128u, {200u, 80u, 60u, 255u},
                                                 {120u, 190u, 90u, 255u})});
  scene.images.emplace(
      ImageId{2u},
      ImageDesc{.name = "surf_b.png",
                .color_space = ImageColorSpace::data,
                .alpha_type = ImageAlphaType::straight,
                .width = 128u,
                .height = 128u,
                .encoded_data = make_checker_png(128u, 128u, {230u, 210u, 90u, 255u},
                                                 {90u, 140u, 220u, 255u})});
  // Image 3: transparent shadow caster color modulation.
  scene.images.emplace(
      ImageId{3u},
      ImageDesc{.name = "shadow.png",
                .color_space = ImageColorSpace::data,
                .alpha_type = ImageAlphaType::straight,
                .width = 128u,
                .height = 128u,
                .encoded_data = make_checker_png(128u, 128u, {220u, 120u, 120u, 255u},
                                                 {120u, 220u, 220u, 255u})});
  // Image 4: textured emissive area light.
  scene.images.emplace(
      ImageId{4u},
      ImageDesc{.name = "light.png",
                .color_space = ImageColorSpace::data,
                .alpha_type = ImageAlphaType::straight,
                .width = 128u,
                .height = 128u,
                .encoded_data = make_checker_png(128u, 128u, {255u, 230u, 160u, 255u},
                                                 {170u, 240u, 255u, 255u})});
  // Image 5: virtual HDR world environment texture.
  scene.images.emplace(
      ImageId{5u},
      ImageDesc{.name = "world.exr",
                .color_space = ImageColorSpace::data,
                .alpha_type = ImageAlphaType::straight,
                .width = env_w,
                .height = env_h,
                .encoded_data = encode_exr_rgba32f(env_w, env_h, env_px)});

  // Surface shader: blend Image 1 & Image 2 into diffuse_bsdf.
  {
    ShaderGraph g;
    const auto t1 = add_uv_image_node(g, ImageId{1u});
    const auto t2 = add_uv_image_node(g, ImageId{2u});
    const auto mix = g.add_node(node_type::mix_color, "MixSurf");
    const auto diff = g.add_node(node_type::diffuse_bsdf, "Diffuse");
    require(g.set_input(mix, "Factor", SocketValue::floating(0.5f)) &&
                g.connect({t1, "Color"}, mix, "A") &&
                g.connect({t2, "Color"}, mix, "B") &&
                g.connect({mix, "Color"}, diff, "Color") &&
                g.set_input(diff, "Roughness", SocketValue::floating(0.0f)),
            "failed to build Test 5 surface shader");
    g.set_root(ShaderDomain::surface, OutputRef{diff, "Closure"});
    scene.materials.emplace(MaterialId{1u},
                            MaterialDesc{.name = "ReceiverMat", .shader = std::move(g)});
  }

  // Transparent shadow caster shader (invisible to camera rays so shadow stage runs).
  {
    ShaderGraph g;
    const auto t3 = add_uv_image_node(g, ImageId{3u});
    const auto transp = g.add_node(node_type::transparent_bsdf, "Transp");
    require(g.connect({t3, "Color"}, transp, "Color"),
            "failed to build Test 5 transparent shader");
    g.set_root(ShaderDomain::surface, OutputRef{transp, "Closure"});
    scene.materials.emplace(MaterialId{2u},
                            MaterialDesc{.name = "CasterMat", .shader = std::move(g)});
  }

  // Area light emission shader.
  {
    ShaderGraph g;
    const auto geo = g.add_node(node_type::geometry, "Geo");
    const auto p2v = g.add_node(node_type::point_to_vector, "ParamToVec");
    const auto tex = g.add_node(node_type::image_texture, "LightTex");
    const auto em = g.add_node(node_type::emission, "LightEm");
    require(g.set_property(tex, "Image", SocketValue::unsigned_integer(4u)) &&
                g.set_property(tex, "Interpolation", SocketValue::string("Linear")) &&
                g.set_property(tex, "Extension", SocketValue::string("REPEAT")) &&
                g.set_property(tex, "Projection", SocketValue::string("FLAT")) &&
                g.set_property(tex, "ProjectionBlend", SocketValue::floating(0.0f)) &&
                g.set_property(tex, "ColorSpace", SocketValue::string("Non-Color")) &&
                g.set_property(tex, "UnassociateAlpha", SocketValue::boolean(false)) &&
                g.connect({geo, "Parametric"}, p2v, "Point") &&
                g.connect({p2v, "Vector"}, tex, "Vector") &&
                g.connect({tex, "Color"}, em, "Color") &&
                g.set_input(em, "Strength", SocketValue::floating(1.0f)),
            "failed to build Test 5 light shader");
    g.set_root(ShaderDomain::surface, OutputRef{em, "Closure"});
    scene.materials.emplace(MaterialId{3u},
                            MaterialDesc{.name = "LightMat", .shader = std::move(g)});
  }

  scene.materials.emplace(MaterialId{4u}, MaterialDesc{.name = "WorldMat",
      .shader = make_textured_world_shader(ImageId{5u})});

  // Receiver quad on left/center covering part of screen so outer pixels hit World background.
  scene.geometries.emplace(
      GeometryId{1u}, make_quad_mesh(-1.2f, 0.35f, -0.9f, 0.9f, 0.0f, MaterialId{1u}));
  // Transparent shadow caster between receiver and light (invisible to camera rays so
  // camera rays hit receiver/light/background while shadow rays must shade CasterMat).
  scene.geometries.emplace(
      GeometryId{2u}, make_quad_mesh(-0.8f, 0.8f, -0.8f, 0.8f, 0.0f, MaterialId{2u}));
  scene.instances.emplace(InstanceId{1u},
                          InstanceDesc{.name = "Receiver",
                                       .geometry = GeometryId{1u},
                                       .source_metadata = ::psycles::scene::InstanceSourceMetadata{.object_index = 0u}});
  scene.instances.emplace(InstanceId{2u},
                          InstanceDesc{.name = "TranspCaster",
                                       .geometry = GeometryId{2u},
                                       .transform = rotated_y_translated(
                                           1.5707963f, 0.55f, 0.1f, 0.35f),
                                       .visibility_mask =
                                           all_ray_visibility &
                                           ~visibility_bit(RayVisibility::camera),
                                       .source_metadata = ::psycles::scene::InstanceSourceMetadata{.object_index = 1u}});

  // Area light tilted 120 deg around Y at (1.1, 0.15, 0.25) so emit_dir = (-0.866, 0, +0.5):
  // visible to primary camera rays (forward_light) AND illuminates receiver (NEE).
  scene.lights.emplace(
      LightId{1u},
      LightDesc{.name = "TexturedAreaLight",
                .type = LightType::area,
                .transform = rotated_y_translated(2.0943951f, 1.1f, 0.15f, 0.25f),
                .color = {1.0f, 1.0f, 1.0f},
                .power = 25.0f,
                .size = 0.9f,
                .size_y = 0.9f,
                .spread = 3.14159265f,
                .normalize = true,
                .is_sphere = false,
                .shader = MaterialId{3u},
                .use_mis = true,
                .cast_shadow = true,
                .visibility_mask = all_ray_visibility,
                .source_metadata = ::psycles::scene::LightSourceMetadata{.object_index = 2u}});

  scene.cameras.emplace(CameraId{1u},
                        CameraDesc{.name = "Cam",
                                   .projection = CameraProjection::orthographic,
                                   .transform = translated(0.0f, 0.0f, 3.0f),
                                   .orthographic_scale = 3.6f});
  scene.active_camera = CameraId{1u};
  scene.world_shader = MaterialId{4u};
  scene.world_sampling = WorldSampling::automatic;
  scene.world_sample_map_resolution = 64u;

  const auto baseline = render_test_scene(
      device, scene, PathScheduler::wavefront_staged, {.enabled = false},
      48u, 32u, 4u);

  const auto baseline_wf = render_test_scene(
      device, scene, PathScheduler::wavefront, {.enabled = false},
      48u, 32u, 4u);
  {
    const auto wf_diff = compare_combined_pass(baseline_wf, baseline);
    std::cout << "  scheduler=2(VT OFF) rmse=" << wf_diff.rmse
              << " max_abs=" << wf_diff.max_abs << '\n';
  }

  const VirtualTextureCacheOptions vt_opts{
      .enabled = true,
      .gpu_cache_budget_bytes = 64ull * 1024ull * 1024ull,
      .physical_tile_size = 64u};

  bool all_ok = true;
  std::string fail_msg;
  auto print_top_diffs = [&](const io::MemoryOutputSink &sink_to_check,
                             std::size_t max_rows) {
    const auto *a = sink_to_check.find(PassKind::combined);
    const auto *b = baseline.find(PassKind::combined);
    struct PixDiff { std::uint32_t x, y; float d; float a[4]; float b[4]; };
    std::vector<PixDiff> top;
    for (std::uint32_t y = 0u; y < 32u; ++y) {
      for (std::uint32_t x = 0u; x < 48u; ++x) {
        const std::size_t off = (static_cast<std::size_t>(y) * 48u + x) * 4u;
        float md = 0.0f;
        for (int c = 0; c < 4; ++c) {
          md = std::max(md, std::abs(a->pixels[off + c] - b->pixels[off + c]));
        }
        if (md > 1e-3f) {
          PixDiff pd{x, y, md, {}, {}};
          for (int c = 0; c < 4; ++c) { pd.a[c] = a->pixels[off + c]; pd.b[c] = b->pixels[off + c]; }
          top.push_back(pd);
        }
      }
    }
    std::sort(top.begin(), top.end(), [](const PixDiff &p, const PixDiff &q) { return p.d > q.d; });
    std::cout << "    diff pixels (>1e-3): " << top.size() << '\n';
    for (std::size_t i = 0u; i < std::min<std::size_t>(top.size(), max_rows); ++i) {
      const auto &p = top[i];
      std::cout << "    px(" << p.x << "," << p.y << ") d=" << p.d
                << " got=(" << p.a[0] << "," << p.a[1] << "," << p.a[2] << "," << p.a[3] << ")"
                << " ref=(" << p.b[0] << "," << p.b[1] << "," << p.b[2] << "," << p.b[3] << ")\n";
    }
  };
  for (const auto sched : {PathScheduler::wavefront,
                           PathScheduler::wavefront_staged,
                           PathScheduler::megakernel}) {
    VirtualTextureCacheStats stats{};
    VirtualTextureCacheStats warm_stats{};
    bool eager = false;
    const bool do_warm =
        (sched == PathScheduler::wavefront ||
         sched == PathScheduler::wavefront_staged);
    io::MemoryOutputSink warm_sink;
    const auto sink = render_test_scene(
        device, scene, sched, vt_opts, 48u, 32u, 4u, &stats, &eager,
        do_warm ? &warm_sink : nullptr, do_warm ? &warm_stats : nullptr);
    if (sched == PathScheduler::megakernel) {
      require(eager, "expected megakernel to activate eager VT fallback");
    } else {
      require(!eager, "expected wavefront scheduler to keep VT active");
      require(stats.virtual_images == 5u, "expected 5 virtual images in Test 5");
    }
    const auto diff = compare_combined_pass(sink, baseline);
    std::cout << "  scheduler=" << static_cast<int>(sched)
              << " eager=" << eager << " decoded=" << stats.images_decoded
              << "/5 rmse=" << diff.rmse << " max_abs=" << diff.max_abs
              << " inv=" << diff.invalid_pixels << '\n';
    if (diff.invalid_pixels != 0u || diff.rmse > 2e-3 || diff.max_abs > 0.02) {
      all_ok = false;
      fail_msg = "Test 5 parity failed: rmse=" + std::to_string(diff.rmse) +
                 " max_abs=" + std::to_string(diff.max_abs);
      print_top_diffs(sink, 5u);
    }
    if (do_warm) {
      const auto warm_diff = compare_combined_pass(warm_sink, baseline);
      const auto batches_delta =
          warm_stats.fault_batches >= stats.fault_batches
              ? (warm_stats.fault_batches - stats.fault_batches)
              : 0ull;
      std::cout << "  scheduler=" << static_cast<int>(sched)
                << " WARM(batches_delta=" << batches_delta << ")"
                << " rmse=" << warm_diff.rmse << " max_abs=" << warm_diff.max_abs
                << " inv=" << warm_diff.invalid_pixels << '\n';
      if (batches_delta != 0u) {
        all_ok = false;
        if (fail_msg.empty()) {
          fail_msg = "Test 5 WARM parity failed: expected batches_delta == 0, got " +
                     std::to_string(batches_delta);
        }
      }
      if (warm_diff.invalid_pixels != 0u || warm_diff.rmse > 2e-3 ||
          warm_diff.max_abs > 0.02) {
        all_ok = false;
        if (fail_msg.empty()) {
          fail_msg = "Test 5 WARM parity failed: rmse=" +
                     std::to_string(warm_diff.rmse) +
                     " max_abs=" + std::to_string(warm_diff.max_abs);
        }
        print_top_diffs(warm_sink, 3u);
      }
    }
  }
  require(all_ok, fail_msg.empty() ? "Test 5 parity failed" : fail_msg);
}

void test_tiered_host_cache(Device &device, Stream &stream) {
  using namespace compiler::svm;
  constexpr unsigned side = 256u;
  std::vector<std::uint8_t> pixels(side * side * 4u);
  for (unsigned i = 0; i < side * side; ++i) {
    pixels[4u * i] = static_cast<std::uint8_t>(i * 13u);
    pixels[4u * i + 1u] = static_cast<std::uint8_t>((i / side) * 7u);
    pixels[4u * i + 2u] = static_cast<std::uint8_t>(i ^ (i >> 7u));
    pixels[4u * i + 3u] = 255u;
  }
  const auto data = encode_png_rgba8(side, side, pixels);
  const auto info = probe_scene_image_info(data, "tiers.png");
  require(info.has_value(), "tier probe failed");
  const std::vector<VtProbedSceneImage> images{
      {.id = ImageId{1u}, .name = "tiers.png", .encoded_data = data,
       .alpha_type = ImageAlphaType::straight, .color_space = ImageColorSpace::srgb,
       .probed = *info}};
  const std::vector<ImageBinding> handles{
      {.resource_id = 1u, .interpolation = ImageInterpolation::linear,
       .extension = ImageExtension::repeat}};
  const auto run = [&](std::uint64_t budget) {
    VirtualTextureCacheOptions opts{
        .enabled = true, .gpu_cache_budget_bytes = 4ull << 20u,
        .physical_tile_size = 64u, .mip_mode = TextureMipMode::isotropic};
    opts.host_decoded_cache_budget_bytes = budget;
    opts.host_prepacked_cache_budget_bytes = 0u;
    std::vector<ImageBindingGpu> bindings{
        make_image_binding(0u, handles[0].interpolation, handles[0].extension)};
    auto vt = VirtualTextureCache::create(device, stream, opts, images, handles, bindings);
    auto result = device.create_buffer<luisa::float4>(1u);
    auto miss = device.create_buffer<luisa::uint>(1u);
    auto shader = device.compile<1>(
        [&](Float footprint, BufferVar<luisa::float4> value, BufferVar<luisa::uint> page) noexcept {
          UInt pending = vt_invalid_page;
          const auto texel = vt->sample_2d_const_mip(
              0, make_float2(0.3515625f, 0.6328125f), make_float2(footprint, 0.f),
              make_float2(0.f, footprint), &pending);
          value.write(0u, texel);
          page.write(0u, pending);
        });
    std::array<luisa::float4, 4> samples{};
    const auto read = [&](unsigned slot, float width) {
      for (unsigned i = 0; i < 5; ++i) {
        std::uint32_t pending{};
        stream << shader(width / side, result, miss).dispatch(1u)
               << miss.copy_to(&pending) << result.copy_to(&samples[slot]) << synchronize();
        if (pending == vt_invalid_page) return;
        vt->service_bitset_misses(stream);
      }
      require(false, "tier test fault replay did not retire");
    };
    read(0, 1.f);
    const auto cold = vt->stats();
    require(cold.images_decoded == 1u, "unexpected cold decode count");
    // Mips 0 and 1 together exceed the tight budget. Level 3 is not resident
    // on the GPU yet and must be served from the original filtered suffix.
    read(1, 8.f);
    require(vt->stats().images_decoded == cold.images_decoded &&
                vt->stats().tiles_loaded > cold.tiles_loaded,
            "retained coarse mip triggered a source decode or never faulted");
    if (budget) {
      require(cold.host_decode_evictions && cold.host_tail_evictions && vt->stats().host_tail_hits,
              "host budget did not evict both fine levels and retain the tail");
    }
    require(vt->evict_pages_below_mip_for_test(stream, 5u) != 0u, "tier eviction failed");
    read(2, 8.f);
    require(vt->stats().images_decoded == cold.images_decoded, "coarse reload decoded source");
    read(3, 1.f);
    require(vt->stats().images_decoded == cold.images_decoded + (budget ? 1u : 0u),
            "fine reload did not decode exactly once");
    return samples;
  };
  const auto full = run(0u);
  const auto tight = run(32u << 10u);
  require(std::memcmp(full.data(), tight.data(), sizeof(full)) == 0 &&
              std::memcmp(&full[0], &full[3], sizeof(full[0])) == 0 &&
              std::memcmp(&full[1], &full[2], sizeof(full[1])) == 0 &&
              std::memcmp(&full[0], &full[1], sizeof(full[0])) != 0,
          "tiered host eviction changed a sample or failed to select distinct mips");
  std::cout << "[PASS] tiered host eviction, coarse hits and bit-exact fine reload\n";
}

} // namespace psycles::test_support::vt_cache

int main(int argc, char **argv) {
  using namespace psycles::test_support::vt_cache;
  if (const int rc = psycles::render::detail::vt_cache_bench::run_if_requested(argc, argv); rc >= 0) { return rc; }
  try {
    if (argc > 2 && std::string_view{argv[2]} == "bench_disk") {
      run_disk_layout_microbench(argc > 3 ? std::string_view{argv[3]} : "");
      return EXIT_SUCCESS;
    }
    const std::string_view backend{argc > 1 ? argv[1] : "fallback"};
    const std::string_view filter{argc > 2 ? argv[2] : ""};
    test_victim_selection();
    test_auxiliary_demand_pairs();
    test_wavefront_demand_ids();
    const bool test5_only = (filter == "test5");
    const bool test9_only = (filter == "test9");
    const bool test10_only = (filter == "test10");
    Context context{argv[0]};
    auto device = context.create_device(backend);
    auto stream = device.create_stream();
    std::cout << "Running Psycles VT tests on backend: " << backend << '\n';

    if (filter.empty() || filter == "transfer") {
      test_transfer_views(device, stream);
      if (filter == "transfer") { return EXIT_SUCCESS; }
    }
    if (filter.empty() || filter == "tiers") {
      test_tiered_host_cache(device, stream);
      if (!filter.empty()) return EXIT_SUCCESS;
    }
    if (filter == "test_slot") {
      test_linear_slot_invariance(device, stream);
      return EXIT_SUCCESS;
    }
    if (filter == "test_aux") {
      test_auxiliary_demand_overflow(device, stream);
      return EXIT_SUCCESS;
    }
    if (filter == "test6") {
      test_dstorage_integration(device);
      return EXIT_SUCCESS;
    }
    if (filter == "large_clear") {
      namespace clear = psycles::render::detail::vt_clear;
      auto shader = clear::compile(device);
      constexpr auto limit = clear::clear_block_size * clear::clear_max_groups;
      constexpr auto size = limit + 1027u;
      auto buffer = device.create_buffer<luisa::uint>(size);
      std::vector<luisa::uint> pixels(size);
      for (const auto count : {31u, limit - 1u, limit, limit + 1u, size - 1u}) {
        std::fill(pixels.begin(), pixels.end(), 0xfefefefeu);
        stream << buffer.copy_from(pixels.data())
               << clear::dispatch(shader, buffer, count)
               << buffer.copy_to(pixels.data()) << synchronize();
        for (std::size_t i = 0; i < size; ++i) {
          if (pixels[i] != (i < count ? 0u : 0xfefefefeu)) {
            throw std::runtime_error("VT clear range failed at " + std::to_string(i));
          }
        }
      }
      std::cout << "[PASS] VT clear dispatch boundary and untouched suffix\n";
    } else if (test9_only) {
#ifdef PSYCLES_HAS_PTEX
      test_analytic_ptex_lod_and_resolution_doubling(device);
#else
      std::cout << "PSYCLES_HAS_PTEX disabled; skipping Test 9\n";
#endif
    } else if (test10_only) {
#ifdef PSYCLES_HAS_PTEX
      test_vt_forced_miss_parity_and_fatal_errors(device, stream);
#else
      std::cout << "PSYCLES_HAS_PTEX disabled; skipping Test 10\n";
#endif
    } else {
      if (!test5_only) {
        test_prepacked_pages_byte_for_byte();
        test_byte4_and_float4_roundtrip(device, stream);
        test_linear_slot_invariance(device, stream);
        test_npot_wrap_filter_matrix(device, stream);
        test_lazy_decode_proof(device);
        test_tiny_budget_eviction_stress(device);
      }
      test_multistage_parity(device);
      if (!test5_only) {
        test_dstorage_integration(device);
        test_path_only_2d_disk_streaming(device);
#ifdef PSYCLES_HAS_PTEX
        test_ptex_native_parity_and_eviction(device);
        test_analytic_ptex_lod_and_resolution_doubling(device);
        test_vt_forced_miss_parity_and_fatal_errors(device, stream);
#endif
      }
    }

    std::cout << (test5_only ? "VT TEST 5 PASSED on " : "ALL VT TESTS PASSED on ")
              << backend << '\n';
    return EXIT_SUCCESS;
  } catch (const std::exception &e) {
    std::cerr << "FAILED: " << e.what() << '\n';
    return EXIT_FAILURE;
  }
}
