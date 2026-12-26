/* SPDX-FileCopyrightText: 2026 Psycles Contributors
 *
 * SPDX-License-Identifier: Apache-2.0 */

#pragma once

// Header-only GPU benchmark support for Psycles Luisa tests (WP2A). No global state.

#include <psycles/platform/host_profiler.h>
#include <luisa/luisa-compute.h>
#include <luisa/backends/ext/debug_capture_ext.hpp>
#include <psycles/platform/cost_model.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iomanip>
#include <iostream>
#include <limits>
#include <numeric>
#include <sstream>
#include <string>
#include <string_view>
#include <system_error>
#include <utility>
#include <vector>

namespace psycles::render::bench {

struct BenchOptions {
    bool enabled{false};             // --benchmark
    uint32_t iterations{15u};        // --iterations N
    uint32_t warmup{3u};             // --warmup N
    uint32_t batch{0u};              // --batch N (0 = auto-scale to ~30 ms, [1, 200])
    uint32_t scale{0u};              // --scale N (0 = test-specific default)
    std::string kernel_filter{};     // --kernel LIST (comma-separated, empty/"all" = all)
    std::string json_path{};         // --json PATH
    bool profile_scope{false};       // --profile-scope
    bool frame_boundary{false};      // --frame-boundary
    bool skip_verify{false};         // --skip-verify
    bool list_only{false};           // --list
};

namespace detail {

[[nodiscard]] inline bool parse_u32(std::string_view text, uint32_t &out) noexcept {
    if (text.empty()) { return false; }
    uint64_t value = 0u;
    for (const char c : text) {
        if (c < '0' || c > '9') { return false; }
        value = value * 10u + static_cast<uint64_t>(c - '0');
        if (value > std::numeric_limits<uint32_t>::max()) { return false; }
    }
    out = static_cast<uint32_t>(value);
    return true;
}

inline void set_env(const char *name, const char *value) noexcept {
#if defined(_WIN32)
    static_cast<void>(::_putenv_s(name, value));
#else
    static_cast<void>(::setenv(name, value, 1));
#endif
}

[[nodiscard]] inline double elapsed_ms(std::chrono::steady_clock::time_point t0) noexcept {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

[[nodiscard]] inline double percentile(const std::vector<double> &sorted, double q) noexcept {
    if (sorted.empty()) { return 0.0; }
    if (sorted.size() == 1u) { return sorted.front(); }
    const double pos = q * static_cast<double>(sorted.size() - 1u);
    const auto lo = static_cast<size_t>(std::floor(std::max(0.0, pos)));
    const auto hi = static_cast<size_t>(std::ceil(std::min(static_cast<double>(sorted.size() - 1u), pos)));
    const double t = pos - static_cast<double>(lo);
    return sorted[lo] * (1.0 - t) + sorted[hi] * t;
}

[[nodiscard]] inline double finite_or_zero(double v) noexcept { return std::isfinite(v) ? v : 0.0; }

[[nodiscard]] inline std::string fixed_str(double v, int precision) noexcept {
    std::ostringstream oss;
    oss << std::fixed << std::setprecision(precision) << finite_or_zero(v);
    return oss.str();
}

inline void write_json_string(std::ostream &out, std::string_view text) noexcept {
    constexpr char kHex[] = "0123456789abcdef";
    out.put('"');
    for (const char raw : text) {
        const auto c = static_cast<unsigned char>(raw);
        if (c == '"') { out << "\\\""; }
        else if (c == '\\') { out << "\\\\"; }
        else if (c == '\b') { out << "\\b"; }
        else if (c == '\f') { out << "\\f"; }
        else if (c == '\n') { out << "\\n"; }
        else if (c == '\r') { out << "\\r"; }
        else if (c == '\t') { out << "\\t"; }
        else if (c < 0x20u) { out << "\\u00" << kHex[(c >> 4u) & 0x0fu] << kHex[c & 0x0fu]; }
        else { out.put(static_cast<char>(c)); }
    }
    out.put('"');
}

} // namespace detail

// Arms capture environment variables before device creation. Idempotent;
// parse_bench_options calls it automatically, and main() may call it again.
inline void apply_bench_capture_env(const BenchOptions &opt) noexcept {
    if ((opt.profile_scope || opt.frame_boundary) && !luisa::get_environment_variable("LUISA_PROFILE_MARKERS").has_value()) {
        detail::set_env("LUISA_PROFILE_MARKERS", "1");
    }
    if (opt.frame_boundary) { detail::set_env("LUISA_VK_FRAME_BOUNDARY", "1"); }
}

// Parses benchmark flags anywhere after argv[1] (the backend name). Accepts
// both "--flag value" and "--flag=value"; unrecognized arguments are ignored.
[[nodiscard]] inline BenchOptions parse_bench_options(int argc, char **argv) noexcept {
    BenchOptions opt{};
    for (int i = 2; argv != nullptr && i < argc; ++i) {
        if (argv[i] == nullptr) { continue; }
        const std::string_view arg{argv[i]};
        if (arg == "--benchmark") { opt.enabled = true; continue; }
        if (arg == "--profile-scope") { opt.profile_scope = true; continue; }
        if (arg == "--frame-boundary") { opt.frame_boundary = true; continue; }
        if (arg == "--skip-verify") { opt.skip_verify = true; continue; }
        if (arg == "--list") { opt.list_only = true; continue; }
        if (!arg.starts_with("--")) { continue; }
        const auto eq = arg.find('=');
        const auto key = arg.substr(0u, eq);
        const bool takes_value = key == "--iterations" || key == "--warmup" ||
                                 key == "--batch" || key == "--scale" ||
                                 key == "--kernel" || key == "--json";
        if (!takes_value) { continue; }
        std::string_view value{};
        if (eq != std::string_view::npos) { value = arg.substr(eq + 1u); }
        else if (i + 1 < argc && argv[i + 1] != nullptr) { value = argv[++i]; }
        else { continue; }
        uint32_t number = 0u;
        if (key == "--iterations" && detail::parse_u32(value, number)) { opt.iterations = number; }
        else if (key == "--warmup" && detail::parse_u32(value, number)) { opt.warmup = number; }
        else if (key == "--batch" && detail::parse_u32(value, number)) { opt.batch = number; }
        else if (key == "--scale" && detail::parse_u32(value, number)) { opt.scale = number; }
        else if (key == "--kernel") { opt.kernel_filter.assign(value.data(), value.size()); }
        else if (key == "--json") { opt.json_path.assign(value.data(), value.size()); }
    }
    apply_bench_capture_env(opt);
    // Queue and cache correctness tests can run without creating a render session.
    platform::host_profiler::register_dump();
    return opt;
}

// Matches empty/"all" or any comma-separated exact/prefix/substring token.
[[nodiscard]] inline bool bench_kernel_selected(const BenchOptions &opt, std::string_view name) noexcept {
    std::string_view filter{opt.kernel_filter};
    if (filter.empty() || filter == "all") { return true; }
    while (!filter.empty()) {
        const auto comma = filter.find(',');
        auto token = filter.substr(0u, comma);
        while (!token.empty() && (token.front() == ' ' || token.front() == '\t')) { token.remove_prefix(1u); }
        while (!token.empty() && (token.back() == ' ' || token.back() == '\t')) { token.remove_suffix(1u); }
        if (token == "all" || (!token.empty() && name.find(token) != std::string_view::npos)) { return true; }
        if (comma == std::string_view::npos) { break; }
        filter.remove_prefix(comma + 1u);
    }
    return false;
}

struct TimingSummary {
    double min_ms{0.0}, median_ms{0.0}, p10_ms{0.0}, p90_ms{0.0}, mean_ms{0.0};
    uint32_t batch{0u}, samples{0u}, iterations{0u}; // iterations = batch * samples
};

struct BenchCaseResult {
    std::string kernel; // canonical name matching cost_model/<backend>/<kernel>.json
    std::string shape;  // e.g. "1048576", "1920x1080"
    uint32_t block_size{0u};
    luisa::uint3 dispatch_size{0u, 0u, 0u};
    TimingSummary timing{};
    double throughput{0.0};
    std::string unit;   // "GB/s", "Mitems/s", "Mrays/s", "Mblocks/s", "Mpx/s", etc.
    bool verified{false};
    std::string correctness{"PASS"};
    std::string cost_model_path;
};

// Returns with_cost_model_option(device, {}, kernel).stats_file_path when
// PSYCLES_COST_MODEL_ENABLE is defined, and "" otherwise.
[[nodiscard]] inline std::string bench_cost_model_path(const luisa::compute::Device &device, std::string_view kernel) noexcept {
#if defined(PSYCLES_COST_MODEL_ENABLE)
    const auto path = psycles::platform::with_cost_model_option(device, {}, kernel).stats_file_path;
    return std::string{path.data(), path.size()};
#else
    static_cast<void>(device);
    static_cast<void>(kernel);
    return {};
#endif
}

// Warmup -> single-dispatch probe (for auto batch) -> `iterations` timed batches
// of `batch` dispatches each, each closed by `stream << synchronize()`.
template<typename DispatchFn>
[[nodiscard]] TimingSummary measure_gpu_kernel(luisa::compute::Stream &stream, const BenchOptions &opt, DispatchFn &&dispatch_once) noexcept {
    TimingSummary out{};
    [[maybe_unused]] auto zone = platform::host_profiler::zone("psycles.bench.measure");
    for (uint32_t i = 0u; i < opt.warmup; ++i) { std::invoke(dispatch_once); }
    stream << luisa::compute::synchronize();
    const auto probe_t0 = std::chrono::steady_clock::now();
    std::invoke(dispatch_once);
    stream << luisa::compute::synchronize();
    const double single_ms = detail::elapsed_ms(probe_t0);
    const uint32_t batch = opt.batch == 0u ?
        static_cast<uint32_t>(std::clamp(static_cast<int>(30.0 / std::max(single_ms, 0.01)), 1, 200)) :
        std::max(1u, opt.batch);
    out.batch = batch;
    if (opt.iterations == 0u) { return out; }
    std::vector<double> samples;
    samples.reserve(opt.iterations);
    for (uint32_t s = 0u; s < opt.iterations; ++s) {
        [[maybe_unused]] auto iteration = platform::host_profiler::zone("psycles.bench.iteration");
        const auto t0 = std::chrono::steady_clock::now();
        for (uint32_t b = 0u; b < batch; ++b) { std::invoke(dispatch_once); }
        stream << luisa::compute::synchronize();
        samples.push_back(detail::elapsed_ms(t0) / static_cast<double>(batch));
        platform::host_profiler::frame_mark("psycles.bench.iteration");
    }
    std::sort(samples.begin(), samples.end());
    out.min_ms = samples.front();
    out.median_ms = detail::percentile(samples, 0.5);
    out.p10_ms = detail::percentile(samples, 0.1);
    out.p90_ms = detail::percentile(samples, 0.9);
    out.mean_ms = std::accumulate(samples.begin(), samples.end(), 0.0) / static_cast<double>(samples.size());
    out.samples = static_cast<uint32_t>(samples.size());
    out.iterations = static_cast<uint32_t>(static_cast<uint64_t>(batch) * samples.size());
    return out;
}

// Brackets one steady-state dispatch in a DebugCaptureExt capture scope (and/or
// a VK_EXT_frame_boundary NVTX marker scope on vk). No-op when neither applies.
template<typename DispatchFn>
void run_profile_scope(luisa::compute::Device &device, luisa::compute::Stream &stream, const BenchOptions &opt,
                       std::string_view label, DispatchFn &&dispatch_once) noexcept {
    const bool vk_boundary = opt.frame_boundary && std::string_view{device.backend_name()} == "vk";
    if (!opt.profile_scope && !vk_boundary) { return; }
    auto *ext = device.extension<luisa::compute::DebugCaptureExt>();
    if (ext == nullptr) { LUISA_WARNING("Requested profile scope, but DebugCaptureExt is unavailable on this backend."); return; }
    auto capture = [&](const luisa::compute::DebugCaptureOption &option) noexcept {
        [[maybe_unused]] auto zone = platform::host_profiler::zone("psycles.bench.capture");
        auto scope = ext->create_scope(luisa::string{label}, stream, option);
        ext->start_capture(scope);
        scope.mark_begin();
        std::invoke(dispatch_once);
        scope.mark_end();
        stream << luisa::compute::synchronize();
        ext->stop_capture();
    };
    if (opt.profile_scope) { capture({}); }
    if (vk_boundary) {
        luisa::compute::DebugCaptureOption option{}; option.tool = luisa::compute::DebugCaptureOption::Tool::NVTX; capture(option);
    }
}

template<typename Kernel>
auto compile_bench_kernel(luisa::compute::Device &device, std::string_view name, Kernel &&kernel) noexcept {
    return device.compile(std::forward<Kernel>(kernel), psycles::platform::make_cost_model_option(device, name));
}

// Writes the per-process benchmark JSON. Creates parent directories and
// returns false on any I/O failure.
[[nodiscard]] inline bool write_bench_json(const std::string &path, std::string_view backend, std::string_view device_name,
                                           std::string_view test_binary, const std::vector<BenchCaseResult> &results) noexcept {
    const std::filesystem::path file_path{path};
    if (file_path.has_parent_path()) {
        std::error_code ec;
        std::filesystem::create_directories(file_path.parent_path(), ec);
        if (ec) { return false; }
    }
    std::ofstream out{file_path, std::ios::trunc};
    if (!out) { return false; }
    out << std::setprecision(9);
    auto str = [&out](std::string_view s) noexcept -> std::ostream & { detail::write_json_string(out, s); return out; };
    auto num = [&out](double v) noexcept -> std::ostream & { return out << detail::finite_or_zero(v); };
    out << "{\n  \"schema_version\": 2,\n  \"backend\": ";
    str(backend) << ",\n  \"device\": ";
    str(device_name) << ",\n  \"test_binary\": ";
    str(test_binary) << ",\n  \"results\": [";
    for (size_t i = 0u; i < results.size(); ++i) {
        const auto &r = results[i];
        const auto &t = r.timing;
        out << (i == 0u ? "\n" : ",\n") << "    {\n      \"kernel\": ";
        str(r.kernel) << ",\n      \"shape\": ";
        str(r.shape) << ",\n      \"block_size\": " << r.block_size
                     << ",\n      \"dispatch_size\": [" << r.dispatch_size.x << ", " << r.dispatch_size.y << ", " << r.dispatch_size.z << "]"
                     << ",\n      \"min_ms\": ";
        num(t.min_ms) << ",\n      \"median_ms\": ";
        num(t.median_ms) << ",\n      \"p10_ms\": "; num(t.p10_ms) << ",\n      \"p90_ms\": ";
        num(t.p90_ms) << ",\n      \"mean_ms\": "; num(t.mean_ms) << ",\n      \"batch\": ";
        out << t.batch << ",\n      \"samples\": " << t.samples << ",\n      \"iterations\": " << t.iterations << ",\n      \"throughput\": ";
        num(r.throughput) << ",\n      \"unit\": "; str(r.unit) << ",\n      \"verified\": " << (r.verified ? "true" : "false") << ",\n      \"correctness\": ";
        str(r.correctness) << ",\n      \"cost_model_path\": "; str(r.cost_model_path) << "\n    }";
    }
    out << (results.empty() ? "]\n}\n" : "\n  ]\n}\n");
    out.flush();
    return out.good();
}

// Prints an aligned summary table without altering std::cout's format flags.
inline void print_bench_summary(const std::vector<BenchCaseResult> &results) noexcept {
    if (results.empty()) { std::cout << "No benchmark cases selected.\n"; return; }
    const std::string headers[] = {"Kernel", "Shape", "Block", "Median ms", "P10-P90 ms", "Throughput", "Unit", "Status"};
    size_t widths[] = {6u, 5u, 5u, 9u, 10u, 10u, 4u, 6u};
    auto format_row = [](const BenchCaseResult &r, std::string (&row)[8]) noexcept {
        row[0] = r.kernel;
        row[1] = r.shape;
        row[2] = std::to_string(r.block_size);
        row[3] = detail::fixed_str(r.timing.median_ms, 4);
        row[4] = detail::fixed_str(r.timing.p10_ms, 4) + "-" + detail::fixed_str(r.timing.p90_ms, 4);
        row[5] = detail::fixed_str(r.throughput, 2);
        row[6] = r.unit;
        row[7] = r.correctness;
    };
    for (const auto &r : results) {
        std::string row[8];
        format_row(r, row);
        for (size_t c = 0u; c < 8u; ++c) { widths[c] = std::max(widths[c], row[c].size()); }
    }
    const auto saved_flags = std::cout.flags();
    auto print_row = [&widths](const std::string (&cols)[8]) noexcept {
        for (size_t c = 0u; c < 8u; ++c) {
            std::cout << ((c >= 2u && c <= 5u) ? std::right : std::left) << std::setw(static_cast<int>(widths[c])) << cols[c]
                      << (c + 1u < 8u ? "  " : "\n");
        }
    };
    print_row(headers);
    for (size_t c = 0u; c < 8u; ++c) { std::cout << std::string(widths[c], '-') << (c + 1u < 8u ? "  " : "\n"); }
    for (const auto &r : results) {
        std::string row[8];
        format_row(r, row);
        print_row(row);
    }
    std::cout.flags(saved_flags);
}

} // namespace psycles::render::bench

namespace psycles_bench = psycles::render::bench;
