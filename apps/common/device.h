#pragma once

#include <psycles/platform/host_profiler.h>

#include <luisa/runtime/context.h>
#include <luisa/runtime/device.h>

#include <charconv>
#include <cstddef>
#include <cstdlib>
#include <iostream>
#include <optional>
#include <string>
#include <string_view>

namespace psycles::apps {

inline constexpr std::string_view device_help =
    "  --list-devices [backend]  List visible devices and exit without loading a scene.\n"
    "  --device-index <n>        Select a zero-based index from that backend's list.\n"
    "                            HIP indices are relative to HIP_VISIBLE_DEVICES.\n"
    "                            Omit the index to use the backend default.\n";

struct RenderDeviceOptions {
    std::string backend;
    std::optional<std::size_t> index;
    bool list_devices{};

    enum class Parse { unrecognized, handled, invalid };

    [[nodiscard]] Parse parse(int &i, int argc, char **argv) {
        const std::string_view arg{argv[i]};
        const auto flag = arg.substr(0, arg.find('='));
        if (flag == "--list-devices") {
            list_devices = true;
            if (arg != flag) return set_backend(arg.substr(flag.size() + 1u));
            if (i + 1 < argc && !std::string_view{argv[i + 1]}.starts_with('-')) {
                return set_backend(argv[++i]);
            }
            return Parse::handled;
        }
        if (flag != "--backend" && flag != "--device-index") {
            return Parse::unrecognized;
        }
        std::string_view value;
        if (arg != flag) {
            value = arg.substr(flag.size() + 1u);
        } else if (i + 1 < argc) {
            value = argv[++i];
        }
        if (flag == "--backend") {
            return set_backend(value);
        }
        std::size_t parsed{};
        if (!index && !value.empty()) {
            const auto end = value.data() + value.size();
            const auto result = std::from_chars(value.data(), end, parsed);
            if (result.ec == std::errc{} && result.ptr == end) {
                index = parsed;
                return Parse::handled;
            }
        }
        std::cerr << "Expected a single --device-index with a non-negative integer.\n";
        return Parse::invalid;
    }

    [[nodiscard]] Parse set_backend(std::string_view name) {
        if (name.empty() || name.starts_with('-') || !backend.empty()) {
            std::cerr << "Expected a single backend name.\n";
            return Parse::invalid;
        }
        backend = name;
        for (auto &c : backend) {
            if (c >= 'A' && c <= 'Z') c = static_cast<char>(c - 'A' + 'a');
        }
        return Parse::handled;
    }

    // Validate explicit indices before importing the scene. Do not enumerate
    // on the default path or while a Vulkan device is live.
    [[nodiscard]] bool prepare(const char *program) {
        platform::host_profiler::register_dump();
        if (!list_devices && !index) return true;
        if (list_devices && index) {
            std::cerr << "Choose either --list-devices or --device-index.\n";
            return false;
        }
        _context.emplace(program);
        bool installed = false;
        for (const auto &name : _context->installed_backends()) {
            if (std::string_view{name.data(), name.size()} == backend) {
                installed = true;
                break;
            }
        }
        if (!installed) {
            std::cerr << "Luisa backend '" << backend << "' is not installed.\n";
            return false;
        }
        const auto names = _context->backend_device_names(backend);
        if (backend == "hip" && std::getenv("HIP_VISIBLE_DEVICES") != nullptr) {
            std::cout << "HIP_VISIBLE_DEVICES is set. Indices refer to the visible devices.\n";
        }
        if (names.empty()) {
            std::cerr << "No visible devices for " << backend << ".\n";
            return false;
        }
        if (index && *index >= names.size()) {
            std::cerr << "--device-index " << *index << " is out of range for " << backend
                      << ". Valid indices are 0 through " << names.size() - 1u << ".\n";
            return false;
        }
        if (list_devices) {
            for (std::size_t i = 0; i < names.size(); ++i) {
                std::cout << backend << '[' << i << "] " << names[i].c_str() << '\n';
            }
        } else {
            std::cout << "Requested " << backend << '[' << *index << "] "
                      << names[*index].c_str() << '\n';
        }
        return true;
    }

    [[nodiscard]] luisa::compute::Device create_device(const char *program) {
        [[maybe_unused]] auto zone = psycles::platform::host_profiler::zone("psycles.app.create_device");
        if (!_context) _context.emplace(program);
        if (!index) return _context->create_device(backend);
        luisa::compute::DeviceConfig config{};
        config.device_index = *index;
        return _context->create_device(backend, &config);
    }

private:
    std::optional<luisa::compute::Context> _context;
};

} // namespace psycles::apps
