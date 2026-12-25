#include "../apps/blender/diagnostics.h"

#include <yyjson.h>

#include <array>
#include <cstdint>
#include <filesystem>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>

namespace {

void require(bool result, const char *what) {
    if (!result) { throw std::runtime_error{what}; }
}

template<typename Inspect>
void check(const std::filesystem::path &file, const char *schema, Inspect inspect) {
    std::unique_ptr<yyjson_doc, decltype(&yyjson_doc_free)> doc{
        yyjson_read_file(file.string().c_str(), 0, nullptr, nullptr), yyjson_doc_free};
    require(doc != nullptr, "could not read diagnostic JSON");
    const auto *root = yyjson_doc_get_root(doc.get());
    require(yyjson_equals_str(yyjson_obj_get(root, "schema"), schema), "wrong schema");
    inspect([root](const char *pointer) {
        const auto *v = yyjson_ptr_get(root, pointer);
        require(v != nullptr, pointer);
        return v;
    });
}

} // namespace

int main(int argc, char **argv) try {
    using namespace psycles;
    require(argc == 2, "expected one output file");
    const auto file = std::filesystem::path{argv[1]};
    render::PathTrace trace{.pixel_x = 11, .pixel_y = 29, .sample = 7};
    trace.slots.front() = {0.5f, -0.25f, 2.f, 1.f};
    require(apps::blender::write_raw_path_trace(trace, file), "path trace");
    check(file, "psycles.cycles-path-trace-raw", [&](auto at) {
        require(yyjson_get_uint(at("/trace_schema_version")) ==
                    render::integrators::transport::trace::version, "trace version");
        require(yyjson_get_uint(at("/pixel_x")) == 11 &&
                yyjson_get_uint(at("/pixel_y")) == 29 &&
                yyjson_get_uint(at("/sample")) == 7, "trace coordinates");
        require(yyjson_arr_size(at("/slots")) == trace.slots.size(), "trace length");
        require(yyjson_get_num(at("/slots/0/1")) == -0.25, "trace value");
    });

    render::SurfaceClosureCountHistogram histogram{};
    histogram.exact = true;
    histogram.counts[0] = 1;
    histogram.counts[3] = 1ull << 34u;
    require(apps::blender::write_surface_closure_count_histogram(histogram, file), "histogram");
    check(file, "psycles.surface-closure-count-histogram.v1", [&](auto at) {
        require(yyjson_get_bool(at("/exact")), "histogram precision");
        require(yyjson_get_uint(at("/surface_events")) == histogram.counts[3] + 1u, "total");
        require(yyjson_get_uint(at("/bins/3/surface_events")) == histogram.counts[3], "bin");
    });

    std::array<io::ProgressiveSampleChunk, 1> chunks{};
    chunks[0].sample_first = 9;
    chunks[0].sample_count = 2;
    auto &pass = chunks[0].passes.emplace_back();
    pass.pass.name = "Combined";
    pass.values = {1.0, 0.5, -2.0, 1.0};
    require(apps::blender::write_sample_chunk_probe(file, 3, 5, 11, chunks), "sample probe");
    check(file, "psycles.sample-chunk-pixel.v1", [](auto at) {
        require(yyjson_get_uint(at("/chunks/0/sample_first")) == 9 &&
                yyjson_get_uint(at("/chunks/0/sample_count")) == 2, "sample address");
        require(yyjson_get_num(at("/chunks/0/passes/Combined/2")) == -2.0, "pass value");
    });
    std::filesystem::remove(file);
    return 0;
} catch (const std::exception &error) {
    std::cerr << error.what() << '\n';
    return 1;
}
