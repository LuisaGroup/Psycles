#include "scene_upload_internal.h"
#include "../path_tracer_generated_coordinates.h"
#include <psycles/luisa/device_execution.h>
#include "../../render/schedule/memory/geometry_residency_plan.h"
#include "../detail/indexed_quads.h"
#include "../detail/indexed_quad_batch.h"
#include "../../render/schedule/memory/vram_residency_planner.h"
#include "../../render/schedule/memory/ooc/accel_cache.h"
#include <psycles/core/parallel.h>
#include "../detail/indexed_quad_packing.h"
#include "../detail/indexed_vertex_packing.h"
#include "path_tracer_scene_upload.h"

#include <luisa/backends/ext/pinned_memory_ext.hpp>
#include <luisa/core/logging.h>
#include <luisa/runtime/rhi/device_memory_info.h>
#include <psycles/compiler/cycles_svm_geometry_scene.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <new>
#include <stdexcept>
#include <string_view>

namespace psycles::luisa_backend::detail {
namespace {

using Layout = IndexedQuads;
using Word = luisa::uint4;
using Aabb = luisa::compute::AABB;
using Clock = std::chrono::steady_clock;

[[nodiscard]] Word bits(float x, float y, float z, float w = 0.f) noexcept {
    return luisa::make_uint4(std::bit_cast<std::uint32_t>(x), std::bit_cast<std::uint32_t>(y),
                             std::bit_cast<std::uint32_t>(z), std::bit_cast<std::uint32_t>(w));
}

// Stream a field into shared pages. Keep only one page of staging and one
// prototype's topology alive per field, independently of placement count.
struct PageWriter {
    SceneUploadBuildState &state;
    luisa::compute::PinnedMemoryExt *pinned;
    std::uint32_t slot;
    std::uint32_t page_words;
    std::uint64_t local_budget_bytes{(std::numeric_limits<std::uint64_t>::max)()};
    std::uint64_t *shared_local_pool{nullptr};
    std::uint64_t size{};
    std::vector<Word> scratch;
    Layout::Field field;
    vertex_packing::Stats stats;
    std::uint64_t payload_bytes{};
    std::uint64_t local_bytes{};
    std::uint64_t host_bytes{};

    PageWriter(SceneUploadBuildState &s, luisa::compute::PinnedMemoryExt *ext, Layout::Field f,
               std::uint32_t capacity = Layout::page_size,
               std::uint64_t local_cap = (std::numeric_limits<std::uint64_t>::max)(),
               std::uint64_t *shared_pool = nullptr)
        : state{s}, pinned{ext}, slot{s.data->indexed_quads->slot(f)}, page_words{capacity},
          local_budget_bytes{local_cap}, shared_local_pool{shared_pool}, field{f} {
        scratch.reserve(page_words);
    }
    void append(Word word) {
        if (size == Layout::tag) { throw std::overflow_error{"indexed quad field address space"}; }
        scratch.emplace_back(word);
        ++size;
        if (scratch.size() == page_words) { flush(); }
    }
    void flush() {
        if (scratch.empty()) { return; }
        auto &scene = *state.data;
        auto &pages = scene.indexed_quads->pages;
        // Logical offsets/page boundaries are invariant under compression.
        // Limit transient encoding storage to one page, even for large meshes.
        std::span<const Word> data{scratch};
        std::vector<Word> packed;
        if (field == Layout::position_normal && scene.indexed_quads->packed_positions) {
            packed = vertex_packing::encode<false>(data, stats);
        } else if (field == Layout::uv && scene.indexed_quads->packed_uv) {
            packed = vertex_packing::encode<true>(data, stats, scene.indexed_quads->split_uv);
        } else if (field == Layout::tangent && scene.indexed_quads->split_frames) {
            namespace vp = vertex_packing;
            auto &layout = *scene.indexed_quads;
            const auto page = slot - layout.slot(field);
            if (page >= Layout::page_count) { throw std::overflow_error{"indexed frame address space"}; }
            packed = vp::encode_field<vp::Field::tangent>(data, stats, true);
            if (vp::replace_with_xyz_if_smaller_or_equal<Word, vp::Field::tangent>(data, packed)) {
                layout.xyz_frame_pages[page >> 5u] |= 1u << (page & 31u);
            }
        } else if (field == Layout::leaf_bounds && scene.indexed_quads->has_delta_pages()) {
            // Page breaks occur between traversal blocks. Packing uses the
            // original padded endpoints, without re-evaluating any bound.
            static_assert(Layout::page_size % vertex_packing::leaf_points == 0u);
            auto &layout = *scene.indexed_quads;
            const auto page = slot - layout.slot(field);
            if (page >= Layout::leaf_page_count) {
                throw std::overflow_error{"indexed leaf address space"};
            }
            packed = vertex_packing::encode_field<vertex_packing::Field::bounds>(data, stats);
            if (layout.leaf_format == Layout::LeafFormat::adaptive &&
                vertex_packing::replace_with_xyz_if_smaller_or_equal(data, packed)) {
                layout.xyz_pages |= std::uint64_t{1u} << page;
            }
        }
        if (!packed.empty()) { data = packed; }
        const auto bytes = data.size_bytes();
        payload_bytes += bytes;
        const bool exceeds_field_cap =
            bytes > local_budget_bytes || local_bytes > local_budget_bytes - bytes;
        const bool exceeds_shared_pool =
            shared_local_pool && bytes > *shared_local_pool;
        const bool use_pinned = pinned && (exceeds_field_cap || exceeds_shared_pool);
        if (use_pinned) {
            auto &page = pages.emplace_back(pinned->allocate_pinned_memory<Word>(
                data.size(), {.write_combined = true, .prefer_host = true}));
            if (!page.native_handle() || page.size_bytes() != bytes) {
                throw std::runtime_error{"invalid mapped refinement page"};
            }
            std::memcpy(page.native_handle(), data.data(), bytes);
            std::atomic_thread_fence(std::memory_order_seq_cst);
            pinned->flush_range(page.handle(), 0ull, bytes);
            host_bytes += bytes;
        } else {
            auto &page = pages.emplace_back(scene.device.create_buffer<Word>(data.size()));
            *state.stream << page.copy_from(data.data()) << synchronize();
            local_bytes += bytes;
            if (shared_local_pool) {
                *shared_local_pool = saturating_sub_u64(*shared_local_pool, bytes);
            }
        }
        scene.heap.emplace_on_update(slot++, pages.back());
        scratch.clear();
    }
};

// Four consecutive xyz records share three uint4 words without quantization.
// The backing writer can flush between any two words, even within a group.
struct XyzWriter {
    PageWriter &pages;
    Word tail{};
    unsigned count{};

    void append(Word v) {
        switch (count++ & 3u) {
            case 0u: tail = v; break;
            case 1u:
                tail.w = v.x;
                pages.append(tail);
                tail = luisa::make_uint4(v.y, v.z, 0u, 0u);
                break;
            case 2u:
                tail.z = v.x;
                tail.w = v.y;
                pages.append(tail);
                tail = luisa::make_uint4(v.z, 0u, 0u, 0u);
                break;
            default: pages.append(luisa::make_uint4(tail.x, v.x, v.y, v.z)); break;
        }
    }
    void finish() {
        if (count & 3u) { pages.append(tail); }
    }
};

struct Box {
    static constexpr float inf = std::numeric_limits<float>::infinity();
    Vec3f lo{inf, inf, inf}, hi{-inf, -inf, -inf};
    void add(const Vec3f &p) noexcept {
        lo.x = std::min(lo.x, p.x); lo.y = std::min(lo.y, p.y); lo.z = std::min(lo.z, p.z);
        hi.x = std::max(hi.x, p.x); hi.y = std::max(hi.y, p.y); hi.z = std::max(hi.z, p.z);
    }
    [[nodiscard]] double area() const noexcept {
        const double x = hi.x - lo.x, y = hi.y - lo.y, z = hi.z - lo.z;
        return 2. * (x * y + x * z + y * z);
    }
    void pad() noexcept {
        constexpr float eps = 8.f * std::numeric_limits<float>::epsilon();
        const auto e = [](float a, float b) { return std::max(1.f, std::max(std::abs(a), std::abs(b))); };
        const float x = eps * e(lo.x, hi.x), y = eps * e(lo.y, hi.y), z = eps * e(lo.z, hi.z);
        lo.x -= x; lo.y -= y; lo.z -= z;
        hi.x += x; hi.y += y; hi.z += z;
    }
    [[nodiscard]] Aabb aabb() const noexcept {
        Aabb r{};
        r.packed_min[0] = lo.x; r.packed_min[1] = lo.y; r.packed_min[2] = lo.z;
        r.packed_max[0] = hi.x; r.packed_max[1] = hi.y; r.packed_max[2] = hi.z;
        return r;
    }
};

// Subdivision siblings are often coherent already. Arbitrarily ordered
// source faces, however, can make even one block span the entire object.
// Measure the actual surface areas at both levels before paying for a map.
struct FaceCenter {
    Vec3f p;
    std::uint32_t id;
};

void split_faces(std::span<FaceCenter> range) {
    if (range.size() <= Layout::leaf_size) { return; }
    Box b;
    for (const auto &f : range) { b.add(f.p); }
    const float x = b.hi.x - b.lo.x, y = b.hi.y - b.lo.y, z = b.hi.z - b.lo.z;
    const auto axis = x >= y && x >= z ? 0 : y >= z ? 1 : 2;
    const auto key = [axis](const FaceCenter &f) {
        return axis == 0 ? f.p.x : axis == 1 ? f.p.y : f.p.z;
    };
    // Split on block boundaries until we can split within a single block.
    const auto unit = range.size() > Layout::block_size ? Layout::block_size : Layout::leaf_size;
    const auto cut = ((range.size() + unit - 1u) / unit / 2u) * unit;
    std::nth_element(range.begin(), range.begin() + cut, range.end(),
                     [key](const FaceCenter &a, const FaceCenter &b) {
                         return key(a) == key(b) ? a.id < b.id : key(a) < key(b);
                     });
    split_faces(range.first(cut));
    split_faces(range.subspan(cut));
}

struct BlockQuality {
    double faces{}, leaves{}, blocks{};
};

BlockQuality measure(const contract::RefinedQuadMesh &mesh, std::span<const FaceCenter> order,
                     std::size_t stride) {
    BlockQuality sum;
    const auto count = mesh.quads.size();
    for (std::size_t b = 0; b < count; b += stride * Layout::block_size) {
        const auto end = std::min(count, b + Layout::block_size);
        Box block;
        for (auto l = b; l < end; l += Layout::leaf_size) {
            Box leaf;
            const auto stop = std::min(end, l + Layout::leaf_size);
            for (auto q = l; q < stop; ++q) {
                Box face;
                for (const auto v : mesh.quads[order.empty() ? q : order[q].id]) {
                    face.add(mesh.positions[v]);
                }
                leaf.add(face.lo);
                leaf.add(face.hi);
                sum.faces += face.area();
            }
            block.add(leaf.lo);
            block.add(leaf.hi);
            sum.leaves += leaf.area();
        }
        sum.blocks += block.area();
    }
    return sum;
}

std::vector<FaceCenter> spatial_order(const contract::RefinedQuadMesh &mesh,
                                      BlockQuality &before, BlockQuality &after) {
    const auto count = mesh.quads.size();
    if (count <= Layout::leaf_size) { return {}; }
    const auto stride = std::max<std::size_t>(1u, count / (256u * Layout::block_size));
    const auto probe = measure(mesh, {}, stride);
    if (probe.blocks + probe.leaves <= 4. * probe.faces) { return {}; }
    const auto original = stride == 1u ? probe : measure(mesh, {}, 1u);
    std::vector<FaceCenter> faces;
    faces.reserve(count);
    for (const auto &q : mesh.quads) {
        Box box;
        for (auto v : q) { box.add(mesh.positions[v]); }
        faces.push_back({{.5f * box.lo.x + .5f * box.hi.x, .5f * box.lo.y + .5f * box.hi.y,
                          .5f * box.lo.z + .5f * box.hi.z}, static_cast<std::uint32_t>(faces.size())});
    }
    split_faces(faces);
    const auto sorted = measure(mesh, faces, 1u);
    // Require enough improvement to offset the indirect index read.
    if (sorted.blocks > original.blocks || sorted.leaves > original.leaves ||
        sorted.blocks + sorted.leaves >= .8 * (original.blocks + original.leaves)) { return {}; }
    before.blocks += original.blocks;
    before.leaves += original.leaves;
    after.blocks += sorted.blocks;
    after.leaves += sorted.leaves;
    return faces;
}

struct PreparedQuads {
    contract::RefinedQuadMesh mesh;
    std::vector<FaceCenter> sorted;
    BlockQuality before, after;
};

PreparedQuads prepare_quads(const contract::TriangleMeshDesc &mesh) {
    PreparedQuads prep;
    auto &refined = prep.mesh;
    refined = mesh.refinement->evaluate(mesh.positions);
    const auto n = refined.positions.size();
    if (n != refined.uv.size() || n != refined.normals.size() ||
        n != refined.tangents.size() || refined.quads.size() != mesh.refinement->quad_count() ||
        n > Layout::tag) {
        throw std::runtime_error{"invalid indexed topology " + mesh.name};
    }
    // Validate before the locality pass indexes the vertex array.
    for (const auto &face : refined.quads) {
        for (auto v : face) {
            if (v >= n) { throw std::runtime_error{"invalid indexed corner " + mesh.name}; }
        }
    }
    prep.sorted = spatial_order(refined, prep.before, prep.after);
    return prep;
}

// Prepare a bounded contiguous range of immutable prototypes. All publication
// and page offsets are handled by the caller in the original geometry order.
template<class MeshAt>
void prepare_quad_batch(std::vector<PreparedQuads> &ready, std::size_t remaining,
                        std::size_t workers, std::uint64_t available, MeshAt get) {
    const auto width = quad_batch_size(remaining, workers, available, [&](std::size_t offset) {
        const auto &mesh = get(offset);
        return mesh.refinement->parallel_working_bytes(mesh.positions.size());
    });
    const auto prepare = [&](std::size_t offset) { ready[offset] = prepare_quads(get(offset)); };
    ready.clear();
    if (width > 1u) {
        try {
            ready.resize(width);
            parallel_for(width, prepare, workers);
            return;
        } catch (const std::bad_alloc &) {
            // Each worker has joined. Release pending meshes before retrying
            // the next single input with the ordinary memory requirement.
            ready.clear();
        }
    }
    ready.push_back(prepare_quads(get(0u)));
}

struct PendingBuild {
    std::size_t index;
    std::vector<Aabb> bounds;
    Buffer<Aabb> input;
};

} // namespace

void upload_indexed_quads(SceneUploadBuildState &state, const contract::SceneSnapshot &snapshot) {
    const auto begin = Clock::now();
    auto &scene = *state.data;
    auto &out = *scene.indexed_quads;
    out.primitives.resize(scene.geometries.size());
    const char *host_geom_env = std::getenv("PSYCLES_OOC_HOST_GEOMETRY");
    const bool allow_host_mapping =
        scene.ooc_accel_cache && host_geometry_enabled(host_geom_env) &&
        !execution_policy(scene.device).is_cpu();
    auto *pinned = allow_host_mapping
        ? scene.device.extension<luisa::compute::PinnedMemoryExt>() : nullptr;
    if (pinned && pinned->device() != scene.device.impl()) { pinned = nullptr; }
    std::vector<contract::GeometryId> order;
    std::uint64_t block_count = 0;
    std::uint64_t total_quads = 0;
    std::uint64_t dense_end = 0;
    for (const auto &[id, mesh] : snapshot.geometries) {
        const auto end = std::uint64_t{state.cycles_primitive_offsets.at(id)} + mesh.triangles.size();
        dense_end = std::max(dense_end, end);
        if (!mesh.refinement) { continue; }
        const auto faces = mesh.refinement->quad_count();
        if (!faces || faces > quad_packing::quad_limit) { throw std::runtime_error{"invalid refined face count"}; }
        total_quads += faces;
        block_count += (faces + Layout::block_size - 1u) >> Layout::block_bits;
        order.emplace_back(id);
    }
    out.primitive_base = quad_packing::primitive_base(dense_end, block_count);
    LUISA_INFO("Indexed primitive layout: dense_end={} first={} padded_triangles={}",
               dense_end, out.primitive_base, block_count * quad_packing::triangles_per_block);
    // Build larger meshes before committing the remaining mapped memory.
    std::stable_sort(order.begin(), order.end(), [&](auto a, auto b) {
        return snapshot.geometries.at(a).refinement->quad_count() >
               snapshot.geometries.at(b).refinement->quad_count();
    });
    if (const auto *mode = std::getenv("PSYCLES_INDEXED_VERTEX_PACKING")) {
        out.split_uv = std::strcmp(mode, "split") == 0;
        const bool both = out.split_uv || std::strcmp(mode, "1") == 0;
        out.packed_positions = both || std::strcmp(mode, "position") == 0;
        out.packed_uv = both || std::strcmp(mode, "uv") == 0;
    }
    const auto *frame_env = std::getenv("PSYCLES_INDEXED_FRAME_PACKING");
    static_assert(Layout::frame_group == vertex_packing::group_size);
    out.split_frames = frame_env && std::strcmp(frame_env, "split") == 0;
    out.packed_frames = out.split_frames || (frame_env && std::strcmp(frame_env, "1") == 0);
    const bool xyz_frames = out.packed_frames && !out.split_frames;
    if (const auto *mask = std::getenv("PSYCLES_INDEXED_LEAF_MASK")) {
        out.use_leaf_mask = std::strcmp(mask, "1") == 0;
    } else {
        out.use_leaf_mask = true;
    }
    LUISA_INFO("Indexed leaf mask: enabled={}", out.use_leaf_mask);
    const auto *compact_env = std::getenv("PSYCLES_INDEXED_QUAD_PACKING");
    static_assert(Layout::leaf_size == 8u && Layout::block_bits == quad_packing::block_bits);
    const std::string_view mode{compact_env ? compact_env : ""};
    const bool compact = mode == "1" || mode == "all" || mode == "all-delta" || mode == "all-auto";
    if (mode == "auto" || mode == "all-auto") {
        out.leaf_format = Layout::LeafFormat::adaptive;
    } else if (mode == "delta" || mode == "all-delta") {
        out.leaf_format = Layout::LeafFormat::delta;
    } else if (mode == "all" || mode == "bounds") {
        out.leaf_format = Layout::LeafFormat::xyz;
    }

    std::array<std::uint64_t, Layout::fields> local_field_caps{};
    local_field_caps.fill((std::numeric_limits<std::uint64_t>::max)());
    std::uint64_t tier1_shared_pool = (std::numeric_limits<std::uint64_t>::max)();
    std::uint64_t *tier1_pool_ptr = nullptr;
    if (pinned) {
        tier1_shared_pool = 0ull;
        tier1_pool_ptr = &tier1_shared_pool;
        const auto &ooc_stats = scene.ooc_accel_cache->stats();
        const bool strict_synthetic_ooc =
            (ooc_stats.gpu_budget_bytes > 0ull &&
             ooc_stats.gpu_budget_bytes < planner_synthetic_budget_threshold_bytes);
        std::uint64_t indexed_local_allowance = 0ull;
        std::uint64_t live_headroom = 0ull;
        std::uint64_t upcoming_mandatory_reserve = 0ull;
        std::uint64_t upcoming_blas_reserve = 0ull;
        std::uint64_t upcoming_curves_reserve = 0ull;
        std::uint64_t indexed_accel_reserve = 0ull;
        std::uint64_t post_blas_reserve = 0ull;
        std::uint64_t dense_svm_reserve = 0ull;
        SteadyBudgetEstimate steady{};
        if (!strict_synthetic_ooc) {
            const auto telemetry = query_planner_budget_telemetry(
                scene.device, scene.ooc_accel_cache->peak_os_budget_bytes(),
                ooc_stats.gpu_budget_bytes > 0ull
                    ? std::optional{ooc_stats.gpu_budget_bytes}
                    : std::nullopt);
            steady = compute_steady_local_ceiling(telemetry);
            live_headroom = steady.live_headroom_bytes;
            const auto mem_info = scene.device.query<luisa::compute::DeviceMemoryInfo>();
            if (mem_info && mem_info->free_bytes.has_value()) {
                live_headroom = std::min(live_headroom, *mem_info->free_bytes);
            }

            indexed_accel_reserve =
                block_count * 212ull +
                static_cast<std::uint64_t>(order.size()) * 65536ull;

            std::uint64_t total_curves = 0ull, total_curve_keys = 0ull, total_curve_segments = 0ull;
            for (const auto &[cid, curve_geom] : snapshot.curve_geometries) {
                static_cast<void>(cid);
                total_curves += curve_geom.curve_first_key.size();
                total_curve_keys += curve_geom.keys.size();
                const bool exterior_controls = contract::curve_uses_four_controls(curve_geom.basis);
                for (std::size_t curve = 0u; curve < curve_geom.curve_first_key.size(); ++curve) {
                    const auto first_k = static_cast<std::size_t>(curve_geom.curve_first_key[curve]);
                    const auto end_k = curve + 1u < curve_geom.curve_first_key.size()
                        ? static_cast<std::size_t>(curve_geom.curve_first_key[curve + 1u])
                        : curve_geom.keys.size();
                    if (exterior_controls) {
                        if (end_k > first_k + 3u) {
                            total_curve_segments += contract::curve_uses_independent_spans(curve_geom.basis)
                                ? (end_k - first_k) / 4u : (end_k - first_k - 3u);
                        }
                    } else if (end_k > first_k + 1u) {
                        total_curve_segments += end_k - first_k - 1u;
                    }
                }
            }
            upcoming_curves_reserve =
                total_curve_segments * 216ull + total_curve_keys * 16ull + total_curves * 16ull;

            const auto base_post_blas_reserve = scene.vram_plan.initialized
                ? scene.vram_plan.initial_ledger.post_blas_steady_bytes()
                : (scene.ooc_post_geometry_reserve > 0ull ? scene.ooc_post_geometry_reserve : (1024ull << 20u));
            post_blas_reserve = saturating_add_u64(
                base_post_blas_reserve,
                scene.has_subsurface ? (256ull << 20u) : (64ull << 20u));

            upcoming_mandatory_reserve = saturating_add_u64(
                indexed_accel_reserve,
                saturating_add_u64(upcoming_curves_reserve, post_blas_reserve));

            const auto blas_total = ooc_stats.total_charged_blas_bytes;
            const auto headroom_after_mandatory =
                saturating_sub_u64(live_headroom, upcoming_mandatory_reserve);
            if (blas_total <= headroom_after_mandatory) {
                upcoming_blas_reserve = blas_total;
            } else if (ooc_stats.gpu_budget_bytes > 0ull) {
                upcoming_blas_reserve = std::min(blas_total, ooc_stats.gpu_budget_bytes);
            } else {
                upcoming_blas_reserve = std::min<std::uint64_t>(blas_total, headroom_after_mandatory / 2u);
            }

            indexed_local_allowance =
                saturating_sub_u64(headroom_after_mandatory, upcoming_blas_reserve);

            if (const auto *limit = std::getenv("PSYCLES_INDEXED_LOCAL_LIMIT_MIB")) {
                std::uint64_t mib{};
                const auto end = limit + std::strlen(limit);
                const auto result = std::from_chars(limit, end, mib);
                if (result.ec == std::errc{} && result.ptr == end && mib <= (UINT64_MAX >> 20u)) {
                    indexed_local_allowance = std::min(indexed_local_allowance, mib << 20u);
                }
            }
        }

        // Allocate local VRAM allowance across PageWriter fields in strict access-frequency
        // tier order before per-mesh streaming so early vertex streams cannot starve leaf_bounds.
        // Share a combined Tier-1 pool between leaf_bounds and leaf_order so unused
        // worst-case slack in leaf_bounds dynamically backs leaf_order.
        std::uint64_t remaining = indexed_local_allowance;
        const auto assign_tier = [&](Layout::Field field, std::uint64_t est_bytes) {
            const auto grant = std::min(remaining, est_bytes);
            local_field_caps[field] = grant;
            remaining = saturating_sub_u64(remaining, grant);
        };

        const std::uint64_t leaf_words_per_block =
            (out.leaf_format == Layout::LeafFormat::direct ||
             out.leaf_format == Layout::LeafFormat::delta) ? 16ull : 12ull;
        const std::uint64_t est_leaves =
            block_count * leaf_words_per_block * sizeof(Word) +
            (block_count ? (16ull << 20u) : 0ull);
        const std::uint64_t max_maps = block_count * 16ull * sizeof(Word);
        tier1_shared_pool = std::min(remaining, est_leaves + max_maps);
        remaining = saturating_sub_u64(remaining, tier1_shared_pool);
        local_field_caps[Layout::leaf_bounds] = tier1_shared_pool;
        local_field_caps[Layout::leaf_order] = tier1_shared_pool;

        if (dense_end > 0ull) {
            dense_svm_reserve = std::min<std::uint64_t>(remaining / 2ull, 512ull << 20u);
            remaining = saturating_sub_u64(remaining, dense_svm_reserve);
        }

        const std::uint64_t est_indices = compact
            ? (block_count * 128ull)
            : (block_count * Layout::block_size * sizeof(Word));
        assign_tier(Layout::indices, est_indices);

        const std::uint64_t est_vertex_stream = total_quads * 2ull * sizeof(Word);
        assign_tier(Layout::position_normal, est_vertex_stream);
        assign_tier(Layout::uv, est_vertex_stream);
        assign_tier(Layout::tangent, est_vertex_stream);

        LUISA_INFO(
            "[ResidencyPlanner] IndexedQuads placement: health={} reason={} live_headroom_mib={:.1f} "
            "indexed_accel_res_mib={:.1f} curves_res_mib={:.1f} blas_res_mib={:.1f} post_res_mib={:.1f} "
            "dense_svm_res_mib={:.1f} indexed_allowance_mib={:.1f} caps_mib=[tier1_pool={:.1f}, "
            "idx={:.1f}, pos={:.1f}, uv={:.1f}, tan={:.1f}]",
            budget_health_name(steady.health), steady.reason,
            static_cast<double>(live_headroom) / (1024.0 * 1024.0),
            static_cast<double>(indexed_accel_reserve) / (1024.0 * 1024.0),
            static_cast<double>(upcoming_curves_reserve) / (1024.0 * 1024.0),
            static_cast<double>(upcoming_blas_reserve) / (1024.0 * 1024.0),
            static_cast<double>(post_blas_reserve) / (1024.0 * 1024.0),
            static_cast<double>(dense_svm_reserve) / (1024.0 * 1024.0),
            static_cast<double>(indexed_local_allowance) / (1024.0 * 1024.0),
            static_cast<double>(tier1_shared_pool) / (1024.0 * 1024.0),
            static_cast<double>(local_field_caps[Layout::indices]) / (1024.0 * 1024.0),
            static_cast<double>(local_field_caps[Layout::position_normal]) / (1024.0 * 1024.0),
            static_cast<double>(local_field_caps[Layout::uv]) / (1024.0 * 1024.0),
            static_cast<double>(local_field_caps[Layout::tangent]) / (1024.0 * 1024.0));
    }

    PageWriter positions{state, pinned, Layout::position_normal, Layout::page_size, local_field_caps[Layout::position_normal]};
    PageWriter indices{state, pinned, Layout::indices, Layout::page_size, local_field_caps[Layout::indices]};
    PageWriter texcoords{state, pinned, Layout::uv, Layout::page_size, local_field_caps[Layout::uv]};
    PageWriter tangents{state, pinned, Layout::tangent,
                        xyz_frames ? Layout::frame_page_words : Layout::page_size,
                        local_field_caps[Layout::tangent]};
    XyzWriter frames{tangents};
    PageWriter leaves{state, pinned, Layout::leaf_bounds, Layout::page_size, local_field_caps[Layout::leaf_bounds], tier1_pool_ptr};
    XyzWriter compact_leaves{leaves};
    PageWriter maps{state, pinned, Layout::leaf_order, Layout::page_size, local_field_caps[Layout::leaf_order], tier1_pool_ptr};
    BlockQuality before{}, after{};
    std::size_t permuted{};
    std::vector<luisa::uint2> blocks;
    blocks.reserve(block_count);
    static_assert(Layout::block_size == quad_packing::block_size);
    static_assert(Layout::tag == quad_packing::quad_limit);
    std::vector<luisa::uint2> directory;
    if (compact) { directory.reserve(block_count); }
    std::size_t narrow_blocks{}, wide_blocks{};
    std::vector<PendingBuild> pending;
    std::size_t pending_bounds = 0u;
    const bool release_bounds = execution_policy(scene.device).can_release_procedural_bounds();
    double prepare_s = 0., submit_s = 0.;
    const auto submit = [&] {
        if (pending.empty()) { return; }
        const auto t0 = Clock::now();
        for (auto &p : pending) {
            p.input = scene.device.create_buffer<Aabb>(p.bounds.size());
            auto &primitive = out.primitives[p.index];
            primitive = scene.device.create_procedural_primitive(p.input, static_scene_accel_option());
            *state.stream << p.input.copy_from(p.bounds.data()) << primitive.build();
        }
        *state.stream << synchronize();
        // A software intersector may still reference the original bounds.
        if (!release_bounds) {
            for (auto &p : pending) { out.retained_bounds.emplace_back(std::move(p.input)); }
        }
        pending.clear();
        pending_bounds = 0u;
        submit_s += std::chrono::duration<double>(Clock::now() - t0).count();
    };
    const auto elapsed = [&] { return std::chrono::duration<double>(Clock::now() - begin).count(); };
    std::uint64_t vertices = 0u, triangles = 0u;
    std::size_t done = 0;
    LUISA_INFO("Indexed quads: meshes={} blocks={} mapped={} block_size={} leaf_size={}",
               order.size(), block_count, pinned != nullptr, Layout::block_size, Layout::leaf_size);
    const auto *parallel = std::getenv("PSYCLES_PARALLEL_COMPILE");
    const auto workers = !parallel || std::string_view{parallel} == "1"
                             ? default_parallel_threads() : 1u;
    std::vector<PreparedQuads> ready;
    std::size_t next = 0u, largest_batch = 0u, concurrent_meshes = 0u;
    for (const auto id : order) {
        const auto index = state.geometry_indices.at(id);
        const auto &mesh = snapshot.geometries.at(id);
        if (done == next) {
            const auto t0 = Clock::now();
            GeometryMemoryBudget budget{};
            if (workers > 1u && order.size() - done > 1u &&
                mesh.refinement->parallel_working_bytes(mesh.positions.size())) {
                if (!query_geometry_budget(scene.device, budget)) { budget = {}; }
            }
            prepare_quad_batch(ready, order.size() - done, workers, budget.host_available,
                               [&](std::size_t i) -> const auto & {
                                   return snapshot.geometries.at(order[done + i]);
                               });
            next += ready.size();
            largest_batch = std::max(largest_batch, ready.size());
            if (ready.size() > 1u) { concurrent_meshes += ready.size(); }
            prepare_s += std::chrono::duration<double>(Clock::now() - t0).count();
        }
        // Consume in stable order and free each input as soon as its pages
        // are written. Workers never access the device, stream or heap.
        auto prep = std::move(ready[ready.size() - (next - done)]);
        const auto &refined = prep.mesh;
        const auto n = refined.positions.size();
        const auto count = refined.quads.size();
        if (n > Layout::tag - positions.size) {
            throw std::runtime_error{"invalid indexed topology " + mesh.name};
        }
        if (!mesh.generated_transform) {
            const auto mapping = make_generated_coordinate_mapping(refined.positions);
            state.geometry_gpu[index].generated_transform = to_luisa(mapping.object_to_generated);
            state.uploads[index].generated_transform = state.geometry_gpu[index].generated_transform;
        }
        const auto start = static_cast<std::uint32_t>(positions.size);
        const auto append_frame = [&](Word frame) {
            if (xyz_frames) {
                frames.append(frame);
                if ((positions.size & (Layout::frame_group - 1u)) == 0u) {
                    frames.append(luisa::make_uint4(index, 0u, 0u, 0u));
                }
            } else {
                frame.w = index;
                tangents.append(frame);
            }
        };
        Word uv_pair{};
        const auto append_vertex = [&](std::uint32_t i) {
            const auto &p = refined.positions[i], &normal = refined.normals[i], &t = refined.tangents[i];
            auto pos = bits(p.x, p.y, p.z);
            pos.w = compiler::cycles_svm::pack_geometry_normal({normal.x, normal.y, normal.z}).value;
            const auto second = positions.size & 1u;
            positions.append(pos);
            append_frame(bits(t.x, t.y, t.z));
            const auto st = refined.uv[i];
            if (!second) {
                uv_pair = bits(st.x, st.y, st.x, st.y);
            } else {
                uv_pair.z = std::bit_cast<std::uint32_t>(st.x);
                uv_pair.w = std::bit_cast<std::uint32_t>(st.y);
                texcoords.append(uv_pair);
            }
        };
        const auto shader_index = state.cycles_primitive_offsets.at(id);
        const auto first_quad = static_cast<std::uint32_t>(blocks.size() * Layout::block_size);
        state.geometry_gpu[index].cycles_primitive_offset = out.primitive_base + first_quad * 2u;
        if (compact) {
            quad_packing::Encoder encoder{n, start};
            quad_packing::Block packed;
            for (std::size_t i = 0; i < count; i += Layout::block_size) {
                const auto group = std::span{refined.quads}.subspan(i, std::min<std::size_t>(Layout::block_size, count - i));
                encoder.encode(group, packed, append_vertex);
                directory.emplace_back(luisa::make_uint2(
                    quad_packing::pack_address(indices.size) | packed.flags, packed.first_center));
                if (packed.flags & quad_packing::grid) {
                    (packed.flags & quad_packing::wide ? wide_blocks : narrow_blocks)++;
                }
                for (std::uint32_t j = 0; j < packed.word_count(); ++j) {
                    const auto &q = packed.words[j];
                    indices.append(luisa::make_uint4(q[0], q[1], q[2], q[3]));
                }
            }
            encoder.finish(append_vertex);
        } else {
            for (std::uint32_t i = 0; i < n; ++i) { append_vertex(i); }
            for (const auto &f : refined.quads) {
                indices.append(luisa::make_uint4(start + f[0], start + f[1], start + f[2], start + f[3]));
            }
            while (indices.size % Layout::block_size) { indices.append(Word{}); }
        }
        const auto align = out.packed_frames ? Layout::frame_group : 2u;
        while (positions.size & (align - 1u)) {
            if (positions.size & 1u) { texcoords.append(uv_pair); }
            uv_pair = Word{};
            positions.append(Word{});
            append_frame(Word{});
        }
        const auto &sorted = prep.sorted;
        before.blocks += prep.before.blocks;
        before.leaves += prep.before.leaves;
        after.blocks += prep.after.blocks;
        after.leaves += prep.after.leaves;
        if (!sorted.empty()) {
            ++permuted;
            // Only a partial final block needs padding between prototypes.
            if (out.packed_bounds()) {
                while (maps.size % quad_packing::map_alignment) { maps.append(Word{}); }
            }
        }
        auto &batch = pending.emplace_back();
        batch.index = index;
        batch.bounds.reserve((count + Layout::block_size - 1u) / Layout::block_size);
        for (std::size_t block = 0; block < count; block += Layout::block_size) {
            const auto end = std::min(count, block + Layout::block_size);
            const auto length = static_cast<std::uint32_t>(end - block);
            const auto payload = out.packed_bounds()
                ? quad_packing::pack_leaf_block(length, !sorted.empty(), maps.size) : length;
            blocks.emplace_back(luisa::make_uint2(shader_index, payload));
            Box bounds;
            for (auto leaf = block; leaf < end; leaf += Layout::leaf_size) {
                Box sub;
                const auto stop = std::min(end, leaf + Layout::leaf_size);
                const auto remap = sorted.empty() ? 0u : static_cast<std::uint32_t>(maps.size + 1u);
                Word group{};
                for (auto q = leaf; q < stop; ++q) {
                    const auto id = sorted.empty() ? q : sorted[q].id;
                    for (auto v : refined.quads[id]) { sub.add(refined.positions[v]); }
                    if (remap) {
                        const auto lane = (q - leaf) % 4u;
                        group[lane] = first_quad + static_cast<std::uint32_t>(id);
                        if (lane == 3u || q + 1u == stop) { maps.append(group); }
                    }
                }
                sub.pad();
                bounds.add(sub.lo);
                bounds.add(sub.hi);
                auto lo = bits(sub.lo.x, sub.lo.y, sub.lo.z);
                const auto hi = bits(sub.hi.x, sub.hi.y, sub.hi.z);
                if (out.leaf_format == Layout::LeafFormat::xyz) {
                    compact_leaves.append(lo);
                    compact_leaves.append(hi);
                } else {
                    lo.w = out.packed_bounds() ? 0u : remap;
                    leaves.append(lo);
                    leaves.append(hi);
                }
            }
            batch.bounds.emplace_back(bounds.aabb());
        }
        const auto coordinates = 2u * blocks.size() * (Layout::block_size / Layout::leaf_size);
        if (out.leaf_format == Layout::LeafFormat::xyz) {
            while (compact_leaves.count < coordinates) { compact_leaves.append(Word{}); }
        } else {
            while (leaves.size < coordinates) { leaves.append(Word{}); }
        }
        pending_bounds += batch.bounds.size();
        if (pending_bounds >= (1u << 18u) || pending.size() >= 128) { submit(); }
        vertices += n;
        triangles += 2u * count;
        ++done;
        if (done % 512u == 0u || n >= 5000000u) {
            LUISA_INFO("Indexed quads: {}/{} vertices={} triangles={} time={:.2f}s",
                       done, order.size(), vertices, triangles, elapsed());
        }
    }
    submit();
    positions.flush();
    indices.flush();
    texcoords.flush();
    for (const auto *field : {&positions, &texcoords}) {
        if (!field->stats.blocks) { continue; }
        LUISA_INFO("Indexed vertex packing: field={} blocks={} wide={} raw_bytes={} encoded_bytes={} short={}",
                   field == &positions ? "position" : "uv", field->stats.blocks,
                   field->stats.spills - field->stats.short_spills,
                   field->size * sizeof(Word), field->payload_bytes, field->stats.short_spills);
    }
    frames.finish();
    tangents.flush();
    if (out.packed_frames) {
        LUISA_INFO("Indexed frame packing: vertices={} padded_vertices={} frame_bytes={} "
                   "blocks={} wide={} short={}", vertices, positions.size, tangents.payload_bytes,
                   tangents.stats.blocks, tangents.stats.spills - tangents.stats.short_spills,
                   tangents.stats.short_spills);
    }
    if (out.split_frames) {
        const auto pages = tangents.slot - out.slot(Layout::tangent);
        std::uint32_t xyz = 0u;
        for (auto bits : out.xyz_frame_pages) { xyz += static_cast<std::uint32_t>(std::popcount(bits)); }
        LUISA_INFO("Indexed frame pages: xyz={} split={}", xyz, pages - xyz);
        if (xyz == pages) { out.split_frames = false; }
    }
    if (out.leaf_format == Layout::LeafFormat::xyz) {
        constexpr auto per_block = Layout::block_size / Layout::leaf_size;
        const auto raw = blocks.size() * per_block * 2u;
        if (compact_leaves.count != raw || leaves.size != raw / 4u * 3u) {
            throw std::logic_error{"invalid indexed leaf bounds length"};
        }
        LUISA_INFO("Indexed leaf packing: blocks={} raw_bytes={} encoded_bytes={}",
                   blocks.size(), raw * sizeof(Word), leaves.size * sizeof(Word));
    }
    leaves.flush();
    if (out.has_delta_pages()) {
        if (leaves.stats.blocks != blocks.size()) {
            throw std::logic_error{"invalid indexed leaf block count"};
        }
        LUISA_INFO("Indexed leaf packing: blocks={} raw_bytes={} encoded_bytes={} wide={}",
                   blocks.size(), leaves.size * sizeof(Word), leaves.payload_bytes, leaves.stats.spills);
        if (out.leaf_format == Layout::LeafFormat::adaptive) {
            const auto pages = leaves.slot - out.slot(Layout::leaf_bounds);
            const auto xyz = static_cast<std::uint32_t>(std::popcount(out.xyz_pages));
            LUISA_INFO("Indexed leaf pages: xyz={} delta={}", xyz, pages - xyz);
            // No per-block test in the kernel for a homogeneous field.
            if (xyz == 0u) { out.leaf_format = Layout::LeafFormat::delta; }
            if (xyz == pages) {
                out.leaf_format = Layout::LeafFormat::xyz;
                if (pages == 1u) { out.xyz_pages = 0u; }
            }
        }
    }
    maps.flush();
    LUISA_INFO("Indexed spatial order: meshes={} map_bytes={} block_area={:.3f}->{:.3f} "
               "leaf_area={:.3f}->{:.3f}", permuted, maps.size * sizeof(Word),
               before.blocks, after.blocks, before.leaves, after.leaves);
    if (compact) {
        if (directory.size() != blocks.size()) { throw std::logic_error{"invalid packed index directory"}; }
        out.packed_indices = scene.device.create_buffer<luisa::uint2>(directory.size());
        *state.stream << out.packed_indices.copy_from(directory.data());
        LUISA_INFO("Indexed quad packing: narrow={} wide={} raw={} index_bytes={} directory_bytes={}",
                   narrow_blocks, wide_blocks, blocks.size() - narrow_blocks - wide_blocks,
                   indices.size * sizeof(Word), directory.size() * sizeof(luisa::uint2));
    }
    out.blocks = scene.device.create_buffer<luisa::uint2>(blocks.size());
    *state.stream << out.blocks.copy_from(blocks.data()) << synchronize();
    LUISA_INFO("Indexed quad preparation: largest_batch={} concurrent_meshes={} "
               "prepare_s={:.3f} submit_sync_s={:.3f}",
               largest_batch, concurrent_meshes, prepare_s, submit_s);
    const auto total_local_bytes =
        positions.local_bytes + indices.local_bytes + texcoords.local_bytes +
        tangents.local_bytes + leaves.local_bytes + maps.local_bytes;
    const auto total_host_bytes =
        positions.host_bytes + indices.host_bytes + texcoords.host_bytes +
        tangents.host_bytes + leaves.host_bytes + maps.host_bytes;
    LUISA_INFO("Indexed quads complete: meshes={} vertices={} triangles={} blocks={} pages={} "
               "payload_bytes={} local_mib={:.1f} host_mib={:.1f} local_fields_mib=[bounds={:.1f}, "
               "order={:.1f}, idx={:.1f}, pos={:.1f}, uv={:.1f}, tan={:.1f}] time={:.2f}s",
               done, vertices, triangles, blocks.size(), out.pages.size(),
               positions.payload_bytes + indices.payload_bytes + texcoords.payload_bytes +
                   tangents.payload_bytes + leaves.payload_bytes + maps.payload_bytes,
               static_cast<double>(total_local_bytes) / (1024.0 * 1024.0),
               static_cast<double>(total_host_bytes) / (1024.0 * 1024.0),
               static_cast<double>(leaves.local_bytes) / (1024.0 * 1024.0),
               static_cast<double>(maps.local_bytes) / (1024.0 * 1024.0),
               static_cast<double>(indices.local_bytes) / (1024.0 * 1024.0),
               static_cast<double>(positions.local_bytes) / (1024.0 * 1024.0),
               static_cast<double>(texcoords.local_bytes) / (1024.0 * 1024.0),
               static_cast<double>(tangents.local_bytes) / (1024.0 * 1024.0),
               elapsed());
}

} // namespace psycles::luisa_backend::detail
