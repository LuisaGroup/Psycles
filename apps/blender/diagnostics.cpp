#include "diagnostics.h"

#include <yyjson.h>

#include <cstddef>
#include <iostream>
#include <memory>
#include <string>

namespace psycles::apps::blender {
namespace {

template<typename Populate>
bool write_json(const std::filesystem::path &path, const char *description,
                Populate populate) {
    std::unique_ptr<yyjson_mut_doc, decltype(&yyjson_mut_doc_free)>
        document{yyjson_mut_doc_new(nullptr), yyjson_mut_doc_free};
    if (!document) { return false; }
    auto *root = yyjson_mut_obj(document.get());
    if (!root) { return false; }
    yyjson_mut_doc_set_root(document.get(), root);
    populate(document.get(), root);
    yyjson_write_err error{};
    if (yyjson_mut_write_file(path.string().c_str(), document.get(),
                              YYJSON_WRITE_PRETTY, nullptr, &error)) {
        return true;
    }
    std::cerr << "error: could not write " << description << ": "
              << (error.msg ? error.msg : "unknown error") << '\n';
    return false;
}

} // namespace

bool write_raw_path_trace(const render::PathTrace &trace,
                          const std::filesystem::path &path) {
    return write_json(path, "path trace JSON", [&](auto *document, auto *root) {
        yyjson_mut_obj_add_str(document, root, "schema",
            "psycles.cycles-path-trace-raw");
        yyjson_mut_obj_add_uint(document, root, "trace_schema_version",
            render::integrators::transport::trace::version);
        yyjson_mut_obj_add_uint(document, root, "pixel_x", trace.pixel_x);
        yyjson_mut_obj_add_uint(document, root, "pixel_y", trace.pixel_y);
        yyjson_mut_obj_add_uint(document, root, "sample", trace.sample);
        auto *slots = yyjson_mut_arr(document);
        for (const auto &slot : trace.slots) {
            auto *rgba = yyjson_mut_arr(document);
            for (const auto value : slot) {
                yyjson_mut_arr_add_real(document, rgba, static_cast<double>(value));
            }
            yyjson_mut_arr_add_val(slots, rgba);
        }
        yyjson_mut_obj_add_val(document, root, "slots", slots);
    });
}

bool write_surface_closure_count_histogram(
    const render::SurfaceClosureCountHistogram &histogram,
    const std::filesystem::path &path) {
    return write_json(path, "surface closure histogram", [&](auto *document, auto *root) {
        yyjson_mut_obj_add_str(
            document, root, "schema",
            "psycles.surface-closure-count-histogram.v1");
        yyjson_mut_obj_add_bool(document, root, "exact", histogram.exact);
        auto total = std::uint64_t{0u};
        auto *bins = yyjson_mut_arr(document);
        for (auto count = std::size_t{0u};
             count < histogram.counts.size(); ++count) {
            auto *bin = yyjson_mut_obj(document);
            yyjson_mut_obj_add_uint(document, bin, "closure_count", count);
            yyjson_mut_obj_add_uint(
                document, bin, "surface_events", histogram.counts[count]);
            yyjson_mut_arr_add_val(bins, bin);
            total += histogram.counts[count];
        }
        yyjson_mut_obj_add_uint(document, root, "surface_events", total);
        yyjson_mut_obj_add_val(document, root, "bins", bins);
    });
}

bool write_sample_chunk_probe(
    const std::filesystem::path &path, std::uint32_t pixel_x,
    std::uint32_t pixel_y, std::uint32_t total_samples,
    std::span<const io::ProgressiveSampleChunk> records) {
    return write_json(path, "sample-chunk probe JSON", [&](auto *document, auto *root) {
        yyjson_mut_obj_add_str(document, root, "schema",
            "psycles.sample-chunk-pixel.v1");
        yyjson_mut_obj_add_uint(document, root, "pixel_x", pixel_x);
        yyjson_mut_obj_add_uint(document, root, "pixel_y", pixel_y);
        yyjson_mut_obj_add_str(document, root, "coordinate_convention",
            "Cycles film coordinates; origin lower-left");
        yyjson_mut_obj_add_uint(document, root, "total_samples", total_samples);
        yyjson_mut_obj_add_str(document, root, "value_semantics",
            "delta(progressive_output * rendered_sample_count)");
        auto *chunk_array = yyjson_mut_arr(document);
        for (const auto &record : records) {
            auto *chunk = yyjson_mut_obj(document);
            yyjson_mut_obj_add_uint(document, chunk, "sample_first",
                record.sample_first);
            yyjson_mut_obj_add_uint(document, chunk, "sample_count",
                record.sample_count);
            auto *passes = yyjson_mut_obj(document);
            for (const auto &pass : record.passes) {
                auto *values = yyjson_mut_arr(document);
                for (const auto value : pass.values) {
                    yyjson_mut_arr_add_real(document, values, value);
                }
                yyjson_mut_obj_add_val(document, passes, pass.pass.name.c_str(), values);
            }
            yyjson_mut_obj_add_val(document, chunk, "passes", passes);
            yyjson_mut_arr_add_val(chunk_array, chunk);
        }
        yyjson_mut_obj_add_val(document, root, "chunks", chunk_array);
    });
}

} // namespace psycles::apps::blender
