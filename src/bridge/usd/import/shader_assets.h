#pragma once

#include <psycles/bridge/usd/import/scene_loader.h>
#include <psycles/compiler/graph/usd_material_frontend.h>

#include <cstdint>
#include <filesystem>
#include <fstream>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace psycles::adapter::usd::stage_detail {

struct MdlWrapperParsed {
    std::string shader_id;
    std::map<std::string, compiler::UsdShaderInput, std::less<>> inputs;
    bool ok{false};
};

struct MaterialXDocument {
    struct SurfaceMatRec {
        std::string name;
        std::string surface_node;
    };
    std::vector<SurfaceMatRec> surfacemats;
    std::vector<compiler::UsdShaderNode> nodes;
    std::vector<std::string> unknown_ids;
    bool ok{false};
};

// The first worker to request a source reads it once per import. All presets
// use that snapshot. Compare bytes before reusing a graph, since an editor
// can change a file without changing its length or modification time.
template<typename Document>
class ShaderFiles {
    struct Preset {
        std::once_flag ready;
        std::shared_ptr<const Document> document;
        bool reused{false};
    };
    struct File {
        std::once_flag ready;
        std::shared_ptr<const std::string> bytes;
        std::unordered_map<std::string, Preset> presets;
    };

    std::mutex _mutex;
    std::unordered_map<std::filesystem::path, File> _files;

    [[nodiscard]] static const File *find(const ShaderFiles *previous,
                                          const std::filesystem::path &key) {
        if (!previous) return nullptr;
        const auto it = previous->_files.find(key);
        return it == previous->_files.end() ? nullptr : &it->second;
    }

public:
    template<typename Parse>
    [[nodiscard]] const Document *get(const ShaderFiles *previous,
                                      const std::filesystem::path &path,
                                      std::uintmax_t byte_limit,
                                      const std::string &name, Parse parse) {
        const auto key = path.lexically_normal();
        const auto *old = find(previous, key);
        // Map references survive rehash. Do not hold the map lock for IO,
        // parsing or while waiting on another worker.
        File &file = [&]() -> File & {
            std::lock_guard lock{_mutex};
            return _files[key];
        }();
        std::call_once(file.ready, [&] {
            std::error_code ec;
            const auto size = std::filesystem::file_size(path, ec);
            if (ec || !size || size > byte_limit) return;
            std::ifstream input{path, std::ios::binary};
            std::string bytes(static_cast<std::size_t>(size), '\0');
            if (!input.read(bytes.data(), static_cast<std::streamsize>(size)) ||
                input.peek() != std::char_traits<char>::eof() || input.bad()) return;
            file.bytes = old && old->bytes && bytes == *old->bytes
                             ? old->bytes
                             : std::make_shared<const std::string>(std::move(bytes));
        });
        if (!file.bytes) return nullptr;
        Preset &preset = [&]() -> Preset & {
            std::lock_guard lock{_mutex};
            return file.presets[name];
        }();
        std::call_once(preset.ready, [&] {
            if (old && file.bytes == old->bytes) {
                if (auto it = old->presets.find(name); it != old->presets.end()) {
                    preset.document = it->second.document;
                    preset.reused = true;
                    return;
                }
            }
            preset.document = std::make_shared<const Document>(parse(*file.bytes));
        });
        return preset.document.get();
    }

    // Called after all import workers have joined.
    [[nodiscard]] UsdShaderFileStats stats() const noexcept {
        UsdShaderFileStats result{};
        for (const auto &[path, file] : _files) {
            if (!file.bytes) continue;
            ++result.files_read;
            for (const auto &[name, preset] : file.presets) {
                if (preset.reused) ++result.documents_reused;
                else ++result.documents_parsed;
            }
        }
        return result;
    }
};

struct ShaderArchive {
    ShaderFiles<MdlWrapperParsed> mdl;
    ShaderFiles<MaterialXDocument> material_x;
};

// Only the new archive is published on success. Files and presets absent
// from the new stage are dropped, and no references to older archives remain.
struct ShaderAssets {
    std::shared_ptr<const ShaderArchive> previous;
    std::shared_ptr<ShaderArchive> current{std::make_shared<ShaderArchive>()};
};

} // namespace psycles::adapter::usd::stage_detail
