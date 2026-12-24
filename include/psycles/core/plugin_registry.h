#pragma once

#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace psycles::core {

// A small host-side registry. Each category adds construction with its own
// typed inputs. Lookup snapshots both ownership and identity before recording.
template<typename Plugin>
class PluginRegistry {
    struct Entry {
        std::string name;
        std::shared_ptr<const Plugin> plugin;
    };

    mutable std::mutex _mutex;
    std::vector<Entry> _entries;

protected:
    ~PluginRegistry() = default;

public:
    // Do not run user callbacks or destroy a displaced factory under the lock.
    void register_plugin(std::shared_ptr<const Plugin> plugin) {
        if (!plugin) throw std::invalid_argument{"Null plugin factory"};
        std::string name{plugin->name()};
        if (name.empty()) throw std::invalid_argument{"Empty plugin name"};
        std::lock_guard lock{_mutex};
        for (auto &entry : _entries) {
            if (entry.name == name) {
                entry.plugin.swap(plugin);
                return;
            }
        }
        _entries.emplace_back(std::move(name), std::move(plugin));
    }

    [[nodiscard]] std::shared_ptr<const Plugin> find(std::string_view name) const noexcept {
        std::lock_guard lock{_mutex};
        for (const auto &entry : _entries) {
            if (entry.name == name) return entry.plugin;
        }
        return {};
    }

    [[nodiscard]] std::vector<std::string> registered_names() const {
        std::lock_guard lock{_mutex};
        std::vector<std::string> result;
        result.reserve(_entries.size());
        for (const auto &entry : _entries) result.push_back(entry.name);
        return result;
    }
};

} // namespace psycles::core
