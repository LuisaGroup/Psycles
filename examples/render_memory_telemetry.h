#pragma once

#include <luisa/runtime/device.h>
#include <luisa/runtime/rhi/device_memory_info.h>

#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <string_view>
#include <thread>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <psapi.h>
#endif

namespace psycles::examples {

struct TelemetryMem {
    double peak_rss_mib{};
    double working_set_mib{};
    double vram_usage_mib{};
    double vram_budget_mib{};
    bool has_vram{false};
};

[[nodiscard]] inline TelemetryMem query_memory_telemetry() {
    TelemetryMem mem{};
#ifdef _WIN32
    PROCESS_MEMORY_COUNTERS_EX pmc{};
    if (GetProcessMemoryInfo(
            GetCurrentProcess(),
            reinterpret_cast<PROCESS_MEMORY_COUNTERS *>(&pmc),
            sizeof(pmc))) {
        constexpr double kMiB = 1024.0 * 1024.0;
        mem.peak_rss_mib = static_cast<double>(pmc.PeakWorkingSetSize) / kMiB;
        mem.working_set_mib = static_cast<double>(pmc.WorkingSetSize) / kMiB;
    }

#endif
    return mem;
}

class VramPeakMonitor {
private:
    static constexpr double kMiB = 1024.0 * 1024.0;
    std::atomic<bool> _stop{false};
    std::atomic<std::uint64_t> _peak_vram_bytes{0u};
    std::atomic<std::uint64_t> _budget_bytes{0u};
    std::atomic<std::uint64_t> _last_vram_bytes{0u};
    const luisa::compute::Device &_device;
    std::thread _worker;

    [[nodiscard]] bool sample_device(std::uint64_t &usage, std::uint64_t &budget) noexcept {
        const auto memory = _device.query<luisa::compute::DeviceMemoryInfo>();
        if (!memory || !memory->local_usage_bytes || !memory->local_budget_bytes) return false;
        usage = *memory->local_usage_bytes;
        budget = *memory->local_budget_bytes;
        record_bytes(usage, budget);
        return true;
    }

    void record_bytes(std::uint64_t usage_bytes, std::uint64_t budget_bytes) noexcept {
        _last_vram_bytes.store(usage_bytes, std::memory_order_relaxed);
        _budget_bytes.store(budget_bytes, std::memory_order_relaxed);
        std::uint64_t cur = _peak_vram_bytes.load(std::memory_order_relaxed);
        while (usage_bytes > cur &&
               !_peak_vram_bytes.compare_exchange_weak(
                   cur, usage_bytes,
                   std::memory_order_relaxed, std::memory_order_relaxed)) {}
    }

public:
    VramPeakMonitor(const luisa::compute::Device &device, const std::filesystem::path &exr_path,
                    bool flush_samples = false)
        : _device{device} {
        // Start only after device selection. A process-wide adapter heuristic
        // can silently attribute another GPU's usage to this render.
        std::uint64_t usage{}, budget{};
        if (!sample_device(usage, budget)) return;
        std::filesystem::path sample_path;
        const char *profile = std::getenv("PSYCLES_OOC_PART_TELEMETRY");
        if (!exr_path.empty() &&
            (flush_samples || (profile && std::string_view{profile} == "1"))) {
            sample_path = exr_path;
            sample_path.replace_extension(".vram.csv");
        }
        _worker = std::thread([this, sample_path, flush_samples]() {
            std::ofstream samples;
            if (!sample_path.empty()) {
                samples.open(sample_path);
                samples << "steady_us,local_usage_bytes,local_budget_bytes\n";
            }
            while (!_stop.load(std::memory_order_relaxed)) {
                std::uint64_t usage_bytes = 0u;
                std::uint64_t budget_bytes = 0u;
                if (sample_device(usage_bytes, budget_bytes)) {
                    if (samples.is_open()) {
                        const auto now = std::chrono::steady_clock::now().time_since_epoch();
                        samples << std::chrono::duration_cast<std::chrono::microseconds>(now).count()
                                << ',' << usage_bytes << ',' << budget_bytes << '\n';
                        if (flush_samples) samples.flush();
                    }
                }
                std::this_thread::sleep_for(std::chrono::milliseconds(100));
            }
        });
    }

    ~VramPeakMonitor() noexcept { stop_and_join(); }

    VramPeakMonitor(const VramPeakMonitor &) = delete;
    VramPeakMonitor &operator=(const VramPeakMonitor &) = delete;

    void stop_and_join() noexcept {
        _stop.store(true, std::memory_order_relaxed);
        if (_worker.joinable()) {
            _worker.join();
        }
    }

    TelemetryMem sample_now() noexcept {
        auto mem = query_memory_telemetry();
        std::uint64_t usage{}, budget{};
        mem.has_vram = sample_device(usage, budget);
        if (mem.has_vram) {
            mem.vram_usage_mib = static_cast<double>(usage) / kMiB;
            mem.vram_budget_mib = static_cast<double>(budget) / kMiB;
        }
        return mem;
    }

    [[nodiscard]] double peak_vram_mib() const noexcept {
        return static_cast<double>(_peak_vram_bytes.load(std::memory_order_relaxed)) / kMiB;
    }

    [[nodiscard]] double last_vram_mib() const noexcept {
        return static_cast<double>(_last_vram_bytes.load(std::memory_order_relaxed)) / kMiB;
    }

    [[nodiscard]] double budget_mib() const noexcept {
        return static_cast<double>(_budget_bytes.load(std::memory_order_relaxed)) / kMiB;
    }
};

}// namespace psycles::examples
