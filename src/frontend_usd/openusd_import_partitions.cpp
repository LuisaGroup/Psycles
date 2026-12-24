#include "openusd_point_expansion.h"

#ifdef PSYCLES_HAS_OPENUSD

namespace psycles::frontend_usd {

using namespace stage_detail;

bool UsdSceneSession::StageImport::expand_instances() {
    // Expand PointInstancers (F3) with prototype caching, nested PI recursion (max depth 4),
    // optional APPROX camera-frustum culling, and hard TLAS instance limit enforcement.
    if (!pending_instancers.empty()) {
        return PointExpansion{*this}.run();
    } else if (out.stats.emitted_instances > options.tlas_instance_limit) {
        const std::string diag =
            "TLAS instance limit exceeded: " +
            std::to_string(out.stats.emitted_instances) + " > " +
            std::to_string(options.tlas_instance_limit) +
            "; restrict with --instancers-elements or "
            "--pi-cull-frustum-margin-deg (APPROX)";
        out.diagnostics.push_back(diag);
        out.ok = false;
        return false;
    }
    return true;
}

bool UsdSceneSession::StageImport::PointExpansion::run() {
    for (const auto &pend : load.pending_instancers) {
        PiExpandStats pstats{};
        PiReconcileState rec;
        rec.path = pend.prim.GetPath().GetString();
        placement_group = load.light_links.group(pend.prim.GetPath());
        load.reconcile_id_scratch.clear();
        expand_pi(
            pend.prim,
            pend.world_gf,
            pend.visibility_mask,
            pend.is_caustics_caster,
            pend.is_caustics_receiver,
            0,
            1ull,
            pstats,
            rec,
            0u);
        // Each placement contributes once to the current root. Its sum
        // (modulo 2^128), xor and count combine exactly for global audit.
        if (load.profile.fast) {
            load.global_pi_depth0_hash.merge(rec.depth0_hash);
            load.global_pi_nested_hash.merge(rec.nested_hash);
        }
        load.out.stats.reconcile_pis.push_back(UsdReconcilePiEntry{
            .path = rec.path,
            .raw_instances = rec.raw_instances,
            .authored_masked = rec.authored_masked,
            .active_depth0 = rec.active_depth0,
            .nested_active = rec.nested_active,
            .draw_items = rec.draw_items,
            .renderer_culled = rec.renderer_culled,
            .renderer_capped = rec.renderer_capped,
            .skipped_empty_proto = rec.skipped_empty_proto,
            .skipped_invalid_proto_index = rec.skipped_invalid_proto_index,
            .geometry_substitutions = rec.geometry_substitutions,
            .depth0_sum_hex = rec.depth0_hash.sum_hex(),
            .depth0_xor_hex = rec.depth0_hash.xor_hex(),
            .nested_sum_hex = rec.nested_hash.sum_hex(),
            .nested_xor_hex = rec.nested_hash.xor_hex()});
        std::cout << "[PI] " << rec.path
                  << " instances=" << pstats.emitted
                  << " masked=" << rec.authored_masked
                  << " culled=" << rec.renderer_culled
                  << " capped=" << rec.renderer_capped
                  << " empty_proto=" << rec.skipped_empty_proto
                  << " bad_pidx=" << rec.skipped_invalid_proto_index
                  << " protos=" << pstats.protos
                  << " nested_occ=" << rec.nested_active
                  << " nested_depth=" << pstats.max_depth << '\n';
    }
    nested_pi_cache.clear();
    load.profile.finish("pi_expand");
    if (parallel_pi) {
        std::cout << "PSYCLES_PARALLEL_PI groups=" << parallel_pi_groups
                  << " records=" << parallel_pi_records << '\n';
    }

    if (load.pi_culler.enabled) {
        std::cout << "[PI] APPROX frustum cull margin="
                  << load.options.pi_cull_frustum_margin_deg
                  << " kept=" << total_pi_emitted
                  << " culled=" << total_pi_culled << '\n';
    }
    const std::uint64_t total_tlas_instances =
        base_static_instances + total_pi_emitted + part_set->templates.size();
    load.out.stats.culled_pi_instances = total_pi_culled;
    std::cout << "[PI] total_pi_instances=" << total_pi_emitted
              << " partitioned_pi_instances=" << total_partitioned_count
              << " partitioned_templates=" << part_set->templates.size()
              << " total_instances=" << total_tlas_instances
              << " tlas_limit=" << load.options.tlas_instance_limit << '\n';

    if (total_tlas_instances > load.options.tlas_instance_limit) {
        const std::string diag =
            "TLAS instance limit exceeded: " +
            std::to_string(total_tlas_instances) + " > " +
            std::to_string(load.options.tlas_instance_limit) +
            "; restrict with --instancers-elements or "
            "--pi-cull-frustum-margin-deg (APPROX)";
        load.out.diagnostics.push_back(diag);
        load.out.ok = false;
        return false;
    }

    if (total_partitioned_count > 0ull) {
        if (total_partitioned_count > std::numeric_limits<std::uint32_t>::max()) {
            load.out.diagnostics.emplace_back("Partition placement count exceeds the uint32 index domain");
            load.out.ok = false;
            return false;
        }
        const bool audit_records = !load.options.reconcile_json_path.empty();
        ReconcileChecksum128 source_records;
        PartitionRecordTiming source_time;
        part_set->records.reserve(static_cast<std::size_t>(total_partitioned_count));
        for (auto &chunk : part_chunks) {
            if (audit_records && !source_time.measure([&] {
                for (const auto &r : chunk) {
                    if (r.global_id != source_records.count || r.template_index >= part_set->templates.size()) {
                        return false;
                    }
                    hash_partition_record(source_records, r, part_set->templates[r.template_index]);
                }
                return true;
            })) {
                load.out.diagnostics.push_back("Partition source GID or template mismatch at record " +
                                          std::to_string(source_records.count));
                return false;
            }
            part_set->records.insert(
                part_set->records.end(),
                std::make_move_iterator(chunk.begin()),
                std::make_move_iterator(chunk.end()));
            std::vector<contract::PartitionedInstanceRecord>{}.swap(chunk);
        }
        std::vector<std::vector<contract::PartitionedInstanceRecord>>{}.swap(part_chunks);
        load.profile.finish("partition_collect");

        auto centroid_of = [&](const contract::PartitionedInstanceRecord &r) noexcept -> Vec3f {
            const Vec3f &lc = part_template_metas[r.template_index].local_center;
            const auto &t = r.transform_3x4;
            return {
                t[0] * lc.x + t[1] * lc.y + t[2] * lc.z + t[3],
                t[4] * lc.x + t[5] * lc.y + t[6] * lc.z + t[7],
                t[8] * lc.x + t[9] * lc.y + t[10] * lc.z + t[11]};
        };
        auto compute_centroid_bounds = [&](std::uint32_t first,
                                           std::uint32_t count,
                                           Vec3f &out_min,
                                           Vec3f &out_max) noexcept {
            out_min = {
                std::numeric_limits<float>::max(),
                std::numeric_limits<float>::max(),
                std::numeric_limits<float>::max()};
            out_max = {
                -std::numeric_limits<float>::max(),
                -std::numeric_limits<float>::max(),
                -std::numeric_limits<float>::max()};
            for (std::uint32_t i = 0u; i < count; ++i) {
                const Vec3f c = centroid_of(part_set->records[first + i]);
                out_min.x = std::min(out_min.x, c.x);
                out_min.y = std::min(out_min.y, c.y);
                out_min.z = std::min(out_min.z, c.z);
                out_max.x = std::max(out_max.x, c.x);
                out_max.y = std::max(out_max.y, c.y);
                out_max.z = std::max(out_max.z, c.z);
            }
        };

        struct CellRange {
            std::uint32_t first{};
            std::uint32_t count{};
            Vec3f cmin{};
            Vec3f cmax{};
        };
        const std::uint32_t max_cells = std::clamp<std::uint32_t>(
            load.options.pi_partition_max_cells, 1u, 256u);
        const std::uint32_t max_per_cell = std::max<std::uint32_t>(
            load.options.pi_partition_max_insts_per_cell, 1u);

        std::vector<CellRange> cell_ranges;
        cell_ranges.reserve(max_cells);
        {
            Vec3f rmin{}, rmax{};
            compute_centroid_bounds(
                0u, static_cast<std::uint32_t>(part_set->records.size()), rmin, rmax);
            cell_ranges.push_back(CellRange{
                .first = 0u,
                .count = static_cast<std::uint32_t>(part_set->records.size()),
                .cmin = rmin,
                .cmax = rmax});
        }

        auto split_range = [&](const CellRange &cur, std::uint32_t mid) {
            const float dx = cur.cmax.x - cur.cmin.x;
            const float dy = cur.cmax.y - cur.cmin.y;
            const float dz = cur.cmax.z - cur.cmin.z;
            const int axis = (dx >= dy && dx >= dz) ? 0 : ((dy >= dz) ? 1 : 2);
            auto begin_it = part_set->records.begin() + cur.first;
            auto mid_it = begin_it + mid;
            auto end_it = begin_it + cur.count;
            std::nth_element(
                begin_it, mid_it, end_it,
                [&](const contract::PartitionedInstanceRecord &a,
                    const contract::PartitionedInstanceRecord &b) noexcept {
                    const Vec3f ca = centroid_of(a);
                    const Vec3f cb = centroid_of(b);
                    if (axis == 0) return ca.x < cb.x;
                    if (axis == 1) return ca.y < cb.y;
                    return ca.z < cb.z;
                });
            CellRange left{.first = cur.first, .count = mid};
            CellRange right{.first = cur.first + mid, .count = cur.count - mid};
            compute_centroid_bounds(left.first, left.count, left.cmin, left.cmax);
            compute_centroid_bounds(right.first, right.count, right.cmin, right.cmax);
            return std::pair{left, right};
        };

        while (cell_ranges.size() < max_cells) {
            std::size_t best_idx = 0u;
            std::uint32_t best_count = 0u;
            for (std::size_t ci = 0u; ci < cell_ranges.size(); ++ci) {
                if (cell_ranges[ci].count > best_count) {
                    best_count = cell_ranges[ci].count;
                    best_idx = ci;
                }
            }
            if (best_count < 2u) {
                break;
            }
            // Children are strictly smaller. Tied largest ranges therefore
            // split in ascending index order before any child is eligible.
            // The ranges do not overlap and no worker resizes the vector.
            if (parallel_pi && best_count >= 8192u) {
                std::vector<std::size_t> work;
                const auto base = cell_ranges.size();
                for (auto ci = best_idx; ci < base && base + work.size() < max_cells; ++ci) {
                    if (cell_ranges[ci].count == best_count) work.push_back(ci);
                }
                cell_ranges.resize(base + work.size());
                psycles::parallel_for(work.size(), [&](std::size_t wi) {
                    const auto cur = cell_ranges[work[wi]];
                    const auto [left, right] = split_range(cur, cur.count / 2u);
                    cell_ranges[work[wi]] = left;
                    cell_ranges[base + wi] = right;
                });
            } else {
                const CellRange cur = cell_ranges[best_idx];
                const auto [left, right] = split_range(cur, cur.count / 2u);
                cell_ranges[best_idx] = left;
                cell_ranges.push_back(right);
            }
        }

        load.profile.finish("partition_coarse");
        std::vector<CellRange> coarse_layout;
        std::uint32_t gap_splits = 0;
        const auto surface_area = [](Vec3f lo, Vec3f hi) {
            const double x = static_cast<double>(hi.x) - lo.x;
            const double y = static_cast<double>(hi.y) - lo.y;
            const double z = static_cast<double>(hi.z) - lo.z;
            return 2.0 * (x * y + y * z + x * z);
        };
        const auto include_bounds = [](Vec3f &lo, Vec3f &hi, Vec3f a, Vec3f b) {
            lo = {std::min(lo.x, a.x), std::min(lo.y, a.y), std::min(lo.z, a.z)};
            hi = {std::max(hi.x, b.x), std::max(hi.y, b.y), std::max(hi.z, b.z)};
        };
        if (const auto limit = load.options.pi_partition_page_records; limit != 0u) {
            coarse_layout = cell_ranges;
            std::sort(coarse_layout.begin(), coarse_layout.end(),
                      [](const auto &a, const auto &b) { return a.first < b.first; });
            part_set->coarse_cell_count = static_cast<std::uint32_t>(coarse_layout.size());
            struct PageGroup {
                std::vector<CellRange> pages;
                std::uint32_t gaps{};
            };
            constexpr unsigned bins = 16u;
            const auto coord = [](Vec3f p, unsigned axis) {
                return axis == 0 ? p.x : (axis == 1 ? p.y : p.z);
            };
            struct Bucket {
                Vec3f lo{}, hi{};
                std::uint32_t count{};
            };
            const auto extend = [&](Bucket &dst, const Bucket &src) {
                if (!src.count) return;
                if (!dst.count) { dst = src; return; }
                include_bounds(dst.lo, dst.hi, src.lo, src.hi);
                dst.count += src.count;
            };
            const auto split_pages = [&](auto &&self, const CellRange &range, PageGroup &group) -> void {
                if (range.count <= limit) { group.pages.push_back(range); return; }
                // Keep the old split as an exact measured reference. For
                // uniform density it fills pages without adding fragments.
                const auto leaves = 1u + (range.count - 1u) / limit;
                const auto mid = static_cast<std::uint32_t>(std::uint64_t{range.count} * (leaves / 2u) / leaves);
                auto [left, right] = split_range(range, mid);
                const bool linear = surface_area(range.cmin, range.cmax) == 0.0;
                const auto cost = [&](Vec3f lo, Vec3f hi, std::uint32_t count) {
                    const double extent = std::max({hi.x - lo.x, hi.y - lo.y, hi.z - lo.z});
                    return count * (linear ? extent : surface_area(lo, hi));
                };
                const double balanced_cost = cost(left.cmin, left.cmax, left.count) +
                                             cost(right.cmin, right.cmax, right.count);
                if (balanced_cost > 0.0 && std::isfinite(balanced_cost)) {
                    std::array<double, 3> spans{}, bin_scales{};
                    std::array<std::array<Bucket, bins>, 3> histogram{};
                    for (unsigned axis = 0; axis < 3; ++axis) {
                        spans[axis] = static_cast<double>(coord(range.cmax, axis)) - coord(range.cmin, axis);
                        if (spans[axis] > 0.0) bin_scales[axis] = bins / spans[axis];
                    }
                    const auto bin_for = [&](Vec3f p, unsigned axis) {
                        const double pos = (static_cast<double>(coord(p, axis)) - coord(range.cmin, axis)) * bin_scales[axis];
                        return pos > 0.0 ? static_cast<unsigned>(std::min(pos, static_cast<double>(bins - 1u))) : 0u;
                    };
                    const auto begin = part_set->records.begin() + range.first;
                    const auto end = begin + range.count;
                    for (auto it = begin; it != end; ++it) {
                        const auto center = centroid_of(*it);
                        for (unsigned axis = 0; axis < 3; ++axis) {
                            if (spans[axis] > 0.0) {
                                extend(histogram[axis][bin_for(center, axis)], Bucket{center, center, 1u});
                            }
                        }
                    }
                    // A candidate must separate a real centroid gap and
                    // reduce count-weighted child area by at least 5%.
                    // The population bound caps skewed recursion depth.
                    const auto min_child = std::max({1u, limit / 8u, range.count / 32u});
                    double best_cost = 0.95 * balanced_cost;
                    unsigned chosen_axis = 3u, chosen_bin = 0u;
                    for (unsigned axis = 0; axis < 3; ++axis) {
                        if (!(spans[axis] > 0.0)) continue;
                        std::array<Bucket, bins + 1u> suffix{};
                        for (unsigned i = bins; i > 0u; --i) {
                            suffix[i - 1u] = suffix[i];
                            extend(suffix[i - 1u], histogram[axis][i - 1u]);
                        }
                        Bucket prefix;
                        for (unsigned i = 0u; i + 1u < bins; ++i) {
                            if (!histogram[axis][i].count) continue;
                            extend(prefix, histogram[axis][i]);
                            const auto &rest = suffix[i + 1u];
                            if (std::min(prefix.count, rest.count) < min_child) continue;
                            const double gap = static_cast<double>(coord(rest.lo, axis)) - coord(prefix.hi, axis);
                            if (gap < spans[axis] / bins) continue;
                            const double candidate = cost(prefix.lo, prefix.hi, prefix.count) +
                                                     cost(rest.lo, rest.hi, rest.count);
                            if (candidate < best_cost) {
                                best_cost = candidate;
                                chosen_axis = axis;
                                chosen_bin = i;
                                left = {range.first, prefix.count, prefix.lo, prefix.hi};
                                right = {range.first + prefix.count, rest.count, rest.lo, rest.hi};
                            }
                        }
                    }
                    if (chosen_axis < 3u) {
                        std::partition(begin, end, [&](const auto &record) {
                            return bin_for(centroid_of(record), chosen_axis) <= chosen_bin;
                        });
                        ++group.gaps;
                    }
                }
                self(self, left, group);
                self(self, right, group);
            };
            std::vector<PageGroup> groups(coarse_layout.size());
            const auto split_one = [&](std::size_t i) {
                split_pages(split_pages, coarse_layout[i], groups[i]);
            };
            if (parallel_pi && total_partitioned_count >= 8192u) {
                psycles::parallel_for(groups.size(), split_one);
            } else {
                for (std::size_t i = 0; i < groups.size(); ++i) split_one(i);
            }
            cell_ranges.clear();
            for (std::size_t i = 0; i < groups.size(); ++i) {
                const auto &g = groups[i];
                part_set->coarse_max_records = std::max(part_set->coarse_max_records, coarse_layout[i].count);
                gap_splits += g.gaps;
                cell_ranges.insert(cell_ranges.end(), g.pages.begin(), g.pages.end());
            }
        }
        load.profile.finish("partition_subpages");

        std::sort(
            cell_ranges.begin(), cell_ranges.end(),
            [](const CellRange &a, const CellRange &b) noexcept {
                return a.first < b.first;
            });

        std::uint32_t max_cell_obs = 0u;
        std::uint32_t min_cell_obs = std::numeric_limits<std::uint32_t>::max();
        part_set->cells.resize(cell_ranges.size());
        for (const auto &cr : cell_ranges) {
            max_cell_obs = std::max(max_cell_obs, cr.count);
            min_cell_obs = std::min(min_cell_obs, cr.count);
        }
        const auto bound_cell = [&](std::size_t ci) {
            const auto &cr = cell_ranges[ci];
            Vec3f bmin{
                std::numeric_limits<float>::max(),
                std::numeric_limits<float>::max(),
                std::numeric_limits<float>::max()};
            Vec3f bmax{
                -std::numeric_limits<float>::max(),
                -std::numeric_limits<float>::max(),
                -std::numeric_limits<float>::max()};
            for (std::uint32_t k = 0u; k < cr.count; ++k) {
                const auto &r = part_set->records[cr.first + k];
                const auto &tm = part_template_metas[r.template_index];
                const auto &t = r.transform_3x4;
                const float xs[2]{tm.local_bmin.x, tm.local_bmax.x};
                const float ys[2]{tm.local_bmin.y, tm.local_bmax.y};
                const float zs[2]{tm.local_bmin.z, tm.local_bmax.z};
                for (int xi = 0; xi < 2; ++xi) {
                    for (int yi = 0; yi < 2; ++yi) {
                        for (int zi = 0; zi < 2; ++zi) {
                            const float wx = t[0] * xs[xi] + t[1] * ys[yi] + t[2] * zs[zi] + t[3];
                            const float wy = t[4] * xs[xi] + t[5] * ys[yi] + t[6] * zs[zi] + t[7];
                            const float wz = t[8] * xs[xi] + t[9] * ys[yi] + t[10] * zs[zi] + t[11];
                            bmin.x = std::min(bmin.x, wx);
                            bmin.y = std::min(bmin.y, wy);
                            bmin.z = std::min(bmin.z, wz);
                            bmax.x = std::max(bmax.x, wx);
                            bmax.y = std::max(bmax.y, wy);
                            bmax.z = std::max(bmax.z, wz);
                        }
                    }
                }
            }
            part_set->cells[ci] = contract::InstancedPartitionCell{
                .bounds_min = bmin,
                .bounds_max = bmax,
                .first_record = cr.first,
                .record_count = cr.count};
        };
        if (parallel_pi && total_partitioned_count >= 8192u) {
            psycles::parallel_for(cell_ranges.size(), bound_cell);
        } else {
            for (std::size_t ci = 0; ci < cell_ranges.size(); ++ci) bound_cell(ci);
        }

        if (!coarse_layout.empty()) {
            std::vector<std::uint32_t> occupancy;
            std::vector<double> area_ratios;
            occupancy.reserve(cell_ranges.size());
            area_ratios.reserve(cell_ranges.size());
            std::size_t next_page = 0;
            for (const auto &coarse : coarse_layout) {
                const auto first_page = next_page;
                Vec3f lo = part_set->cells[next_page].bounds_min;
                Vec3f hi = part_set->cells[next_page].bounds_max;
                const auto end_record = coarse.first + coarse.count;
                while (next_page < part_set->cells.size() && part_set->cells[next_page].first_record < end_record) {
                    const auto &page = part_set->cells[next_page++];
                    occupancy.push_back(page.record_count);
                    include_bounds(lo, hi, page.bounds_min, page.bounds_max);
                }
                const auto parent_area = surface_area(lo, hi);
                if (parent_area > 0.0) {
                    for (auto i = first_page; i < next_page; ++i) {
                        const auto &page = part_set->cells[i];
                        area_ratios.push_back(surface_area(page.bounds_min, page.bounds_max) / parent_area);
                    }
                }
            }
            const auto distribution = [](auto &values) {
                if (values.empty()) return std::string{"null"};
                std::sort(values.begin(), values.end());
                const auto n = values.size();
                const double median = 0.5 * (static_cast<double>(values[(n - 1u) / 2u]) + values[n / 2u]);
                std::ostringstream formatted;
                formatted << "{\"min\":" << values.front() << ",\"median\":" << median << ",\"max\":" << values.back() << "}";
                return formatted.str();
            };
            std::ostringstream summary;
            summary << "{\"record_limit\":" << load.options.pi_partition_page_records << ",\"coarse_cells\":"
                    << coarse_layout.size() << ",\"pages\":" << occupancy.size() << ",\"gap_splits\":" << gap_splits
                    << ",\"records_per_page\":" << distribution(occupancy) << ",\"page_to_coarse_area_samples\":"
                    << area_ratios.size() << ",\"page_to_coarse_area_ratio\":" << distribution(area_ratios) << "}";
            load.partition_page_summary = summary.str();
            std::cout << "[PI-Partition] subpages=" << load.partition_page_summary << '\n';
        }

        if (max_cell_obs > max_per_cell) {
            const std::string diag =
                "Partitioned cell instance count (" + std::to_string(max_cell_obs) +
                ") exceeds pi_partition_max_insts_per_cell (" +
                std::to_string(max_per_cell) + ") with " +
                std::to_string(part_set->cells.size()) + " cells";
            load.out.diagnostics.push_back(diag);
            load.out.ok = false;
            return false;
        }

        for (std::size_t ti = 0u; ti < part_set->templates.size(); ++ti) {
            const auto &ptpl = part_set->templates[ti];
            const auto &meta = part_template_metas[ti];
            contract::InstanceDesc tinst;
            tinst.name = "pi_part_tpl_" + std::to_string(ti);
            tinst.geometry = ptpl.geometry;
            tinst.transform = meta.first_transform;
            tinst.visibility_mask = ptpl.ray_visibility;
            tinst.light_links = load.light_links.links(meta.light_group);
            tinst.is_caustics_caster = meta.caster;
            tinst.is_caustics_receiver = meta.receiver;
            tinst.hidden_in_primary_tlas = true;
            load.delta.emplace<contract::UpsertInstance>(
                ptpl.template_instance_id, std::move(tinst));
        }

        load.out.stats.partitioned_pi_instances = part_set->records.size();
        load.out.stats.partitioned_cells = part_set->cells.size();
        load.out.stats.partitioned_templates = part_set->templates.size();
        if (audit_records) {
            ReconcileChecksum128 paged;
            PartitionRecordTiming paged_time;
            const auto count = part_set->records.size();
            const auto words = count / 64u + (count % 64u != 0u);
            const bool valid = paged_time.measure([&] {
                std::vector<std::uint64_t> seen(words, 0u);
                for (const auto &cell : part_set->cells) {
                    if (cell.first_record > count || cell.record_count == 0u ||
                        cell.record_count > count - cell.first_record) return false;
                    for (std::size_t i = cell.first_record; i < std::size_t{cell.first_record} + cell.record_count; ++i) {
                        const auto &r = part_set->records[i];
                        if (r.global_id >= count || r.template_index >= part_set->templates.size()) return false;
                        const auto mask = std::uint64_t{1} << (r.global_id % 64u);
                        auto &word = seen[r.global_id / 64u];
                        if (word & mask) return false;
                        word |= mask;
                        hash_partition_record(paged, r, part_set->templates[r.template_index]);
                    }
                }
                // Repeated record offsets would repeat the same GID. Thus count
                // unique GIDs over in-bounds ranges also proves full offset coverage.
                return paged.count == count && paged.count == source_records.count &&
                       paged.sum_lo == source_records.sum_lo && paged.sum_hi == source_records.sum_hi &&
                       paged.xor_lo == source_records.xor_lo && paged.xor_hi == source_records.xor_hi;
            });
            if (!valid) {
                load.out.diagnostics.push_back("Partition page coverage, GID, template or transform checksum mismatch after " +
                                          std::to_string(paged.count) + " records");
                return false;
            }
            const auto digest_json = [](const ReconcileChecksum128 &d) {
                return "{\"count\":" + std::to_string(d.count) + ",\"sum128\":\"" + d.sum_hex() +
                       "\",\"xor128\":\"" + d.xor_hex() + "\"}";
            };
            const auto cpu_ms = [](const PartitionRecordTiming &t) {
                return t.thread_cpu_ms ? std::to_string(*t.thread_cpu_ms) : std::string{"null"};
            };
            std::ostringstream audit;
            audit << "{\"algorithm\":\"murmur3-x64-128-le-80-v1\",\"source\":" << digest_json(source_records)
                  << ",\"paged\":" << digest_json(paged) << ",\"pages\":" << part_set->cells.size()
                  << ",\"unique_gids\":" << paged.count << ",\"covered_record_offsets\":" << paged.count
                  << ",\"gid_bitset_bytes\":" << words * sizeof(std::uint64_t)
                  << ",\"source_wall_ms\":" << source_time.wall_ms << ",\"paged_wall_ms\":" << paged_time.wall_ms
                  << ",\"source_thread_cpu_ms\":" << cpu_ms(source_time)
                  << ",\"paged_thread_cpu_ms\":" << cpu_ms(paged_time) << "}";
            load.partition_record_summary = audit.str();
            std::cout << "[PI-Partition] record_audit=" << load.partition_record_summary << '\n';
        }
        std::cout << "[PI-Partition] cells=" << part_set->cells.size()
                  << " records=" << part_set->records.size()
                  << " templates=" << part_set->templates.size()
                  << " cell_insts=[" << min_cell_obs << ".." << max_cell_obs << "]\n";
        load.delta.emplace<contract::SetPartitionedInstances>(std::move(part_set));
        load.profile.finish("partition_bounds_and_audit");
    }

    if (load.profile.fast && !staged_pi_instances.empty()) {
        // Template commands are already present. Reserve the ordinary
        // placements and at most four remaining world/camera commands
        // together, before appending them in the original ID order.
        const auto needed = load.delta.commands.size() + staged_pi_instances.size() + 4u;
        if (needed > load.delta.commands.capacity()) {
            load.delta.commands.reserve(needed);
            ++load.profile.pi_command_reserves;
            load.profile.pi_command_relocated_entries += load.delta.commands.size();
        }
    }
    for (const auto &si : staged_pi_instances) {
        contract::InstanceDesc inst;
        inst.name = "pi";
        inst.geometry = si.gid;
        inst.transform = si.transform;
        inst.visibility_mask = si.visibility_mask;
        inst.light_links = load.light_links.links(si.light_group);
        inst.is_caustics_caster = si.is_caustics_caster;
        inst.is_caustics_receiver = si.is_caustics_receiver;
        const contract::InstanceId iid{load.session._next_id++};
        load.delta.emplace<contract::UpsertInstance>(iid, std::move(inst));
        ++load.out.stats.emitted_instances;
        ++load.out.stats.emitted_pi_instances;
    }
    prepared_protos.clear();
    return true;
}

} // namespace psycles::frontend_usd

#endif // PSYCLES_HAS_OPENUSD
