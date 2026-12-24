#include <psycles/core/plugin_registry.h>

#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace {

struct Factory {
    std::string id;
    int value;
    [[nodiscard]] std::string_view name() const noexcept { return id; }
};

struct Registry final : psycles::core::PluginRegistry<Factory> {};

} // namespace

int main() {
    Registry plugins;
    if (plugins.find("absent")) return 1;
    try {
        plugins.register_plugin(nullptr);
        return 2;
    } catch (const std::invalid_argument &) {}
    try {
        plugins.register_plugin(std::make_shared<Factory>("", 0));
        return 3;
    } catch (const std::invalid_argument &) {}
    plugins.register_plugin(std::make_shared<Factory>("Studio.MyPT", 1));
    const auto names = plugins.registered_names();
    if (plugins.find("studio.mypt")) return 4;
    {
        const auto first = plugins.find("Studio.MyPT");
        plugins.register_plugin(std::make_shared<Factory>("other", 3));
        plugins.register_plugin(std::make_shared<Factory>("Studio.MyPT", 2));
        const auto next = plugins.find("Studio.MyPT");
        if (!first || first->value != 1 || !next || next->value != 2) return 5;
    }
    if (names != std::vector<std::string>{"Studio.MyPT"}) return 6;
    return plugins.registered_names() == std::vector<std::string>{"Studio.MyPT", "other"} ? 0 : 7;
}
